/*
 * Cost of moving a GEMV weight from a normal DRAM region into the PIM GEMV layout
 * (the one preloadGemv writes), under the address mapping of the system ini.
 *
 *   ./sim --gtest_filter=PIMXferFixture.*
 *   env PIM_SYSTEM_INI=<system ini> (default system_hbm_64ch.ini)
 *
 * The "normal" region is the row-major weight at consecutive physical addresses from
 * row 4096 of channel 0 / bank 0: where it lands (channels, banks, rows) is decided by
 * the address mapping alone. Each scenario runs in a fresh memory system; cycles are
 * memory clock cycles.
 *
 *   linear_write : write the row-major weight into the normal region
 *   pim_write    : write the weight directly into the PIM layout (preloadGemv)
 *   staged       : read the whole normal region, then write it into the PIM layout
 *   pipelined    : per burst, read it from the normal region and write it to the PIM
 *                  layout, all in flight together (DMA-like; a write may run before its
 *                  read, so the data is not checked)
 *   gemv         : executeGemv + readResult on the PIM copy, for scale
 *
 * pim_write and staged are checked by running the GEMV against the reference output.
 */

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <set>

#include "AddressMapping.h"
#include "FP16.h"
#include "gtest/gtest.h"
#include "tests/KernelAddrGen.h"
#include "tests/PIMKernel.h"
#include "tests/TestCases.h"

using namespace DRAMSim;

namespace
{
const unsigned kNormalRow = 4096;

class PIMXferFixture : public testing::Test
{
  protected:
    const char* systemIni()
    {
        const char* s = getenv("PIM_SYSTEM_INI");
        return s ? s : "system_hbm_64ch.ini";
    }

    struct Ctx
    {
        shared_ptr<MultiChannelMemorySystem> mem;
        shared_ptr<PIMKernel> kernel;

        uint64_t run()
        {
            uint64_t c0 = kernel->getCycle();
            kernel->runPIM();
            return kernel->getCycle() - c0;
        }
    };

    Ctx makeCtx()
    {
        Ctx c;
        c.mem = make_shared<MultiChannelMemorySystem>("ini/HBM2_samsung_2M_16B_x64.ini",
                                                      systemIni(), ".", "xfer", 256 * 64 * 2);
        c.kernel = make_shared<PIMKernel>(c.mem, 64, 1);
        return c;
    }

    // GEMV on the weight already in PIM layout; returns {gemv cycles, #outputs correct}.
    pair<uint64_t, unsigned> runGemv(Ctx& c, DataDim* d, NumpyBurstType* weight)
    {
        uint64_t c0 = c.kernel->getCycle();
        c.kernel->executeGemv(weight, &d->input_npbst_, false);
        unsigned end_col =
            c.kernel->getResultColGemv(d->dimTobShape(d->input_dim_), d->output_dim_);
        vector<BurstType> result(d->output_dim_);
        c.kernel->readResult(result.data(), pimBankType::ODD_BANK, d->output_dim_, 0, 0,
                             end_col);
        c.kernel->runPIM();
        uint64_t cycles = c.kernel->getCycle() - c0;

        unsigned ok = 0;
        for (unsigned i = 0; i < d->output_dim_; i++)
        {
            fp16 m = result[i].fp16ReduceSum();
            fp16 n = d->output_npbst_.getBurst(0).fp16Data_[i];
            if (fp16Equal(m, n, 4, 0.01) || fp16Equal(m, n, 256, 0.7))
                ok++;
        }
        return {cycles, ok};
    }
};

TEST_F(PIMXferFixture, gemv)
{
    const uint32_t output_dim = 4096, input_dim = 1024;

    Ctx c1 = makeCtx();  // loads the config DataDim and PIMAddrManager read
    DataDim* d = new DataDim(KernelType::GEMV, 1, output_dim, input_dim, true);
    NumpyBurstType& w = d->weight_npbst_;
    const size_t n_bst = w.bData.size();
    const double bytes = (double)n_bst * sizeof(BurstType);

    PIMAddrManager amgr(64, 1);
    const uint64_t normal_base = amgr.addrGen(0, 0, 0, 0, kNormalRow, 0);
    auto normalAddr = [&](size_t k) { return normal_base + k * sizeof(BurstType); };

    // channels / max rows per bank the normal region spans under this mapping
    AddrMapping amap;
    set<unsigned> chans;
    set<pair<unsigned, unsigned>> bank_rows;
    for (size_t k = 0; k < n_bst; k++)
    {
        unsigned ch, ra, ba, ro, co;
        amap.addressMapping(normalAddr(k), ch, ra, ba, ro, co);
        chans.insert(ch);
        bank_rows.insert({ch * 64 + ba, ro});
    }

    // 1. linear_write
    for (size_t k = 0; k < n_bst; k++) c1.mem->addTransaction(true, normalAddr(k), &w.bData[k]);
    c1.kernel->addBarrier();
    uint64_t t_linear = c1.run();

    // 2. pim_write
    Ctx c2 = makeCtx();
    c2.kernel->preloadGemv(&w);
    uint64_t t_pim = c2.run();
    auto [t_gemv, ok_pim] = runGemv(c2, d, &w);

    // 3. staged: the normal region of c1 holds the weight
    NumpyBurstType buf = w;
    for (auto& b : buf.bData) b = BurstType();
    for (size_t k = 0; k < n_bst; k++) c1.mem->addTransaction(false, normalAddr(k), &buf.bData[k]);
    c1.kernel->addBarrier();
    uint64_t t_read = c1.run();
    c1.kernel->preloadGemv(&buf);
    uint64_t t_write = c1.run();
    auto ok_staged = runGemv(c1, d, &buf).second;

    // 4. pipelined
    Ctx c4 = makeCtx();
    for (size_t k = 0; k < n_bst; k++) c4.mem->addTransaction(true, normalAddr(k), &w.bData[k]);
    c4.kernel->addBarrier();
    c4.run();
    NumpyBurstType buf4 = w;
    c4.kernel->forEachGemvBurst(&buf4, 0, 0, [&](uint64_t addr, int d_idx) {
        c4.mem->addTransaction(false, normalAddr(d_idx), &buf4.bData[d_idx]);
        c4.mem->addTransaction(true, addr, &buf4.bData[d_idx]);
    });
    c4.kernel->addBarrier();
    uint64_t t_pipe = c4.run();

    auto bpc = [&](uint64_t cyc) { return cyc ? bytes / cyc : 0.0; };
    cout << fixed << setprecision(1);
    cout << "> system=" << systemIni() << " weight=" << output_dim << "x" << input_dim << " ("
         << bytes / (1 << 20) << " MiB)"
         << " normal_region: channels=" << chans.size()
         << " (bank,row)s=" << bank_rows.size() << endl;
    cout << "  linear_write : " << setw(9) << t_linear << " cycles (" << bpc(t_linear)
         << " B/cycle)" << endl;
    cout << "  pim_write    : " << setw(9) << t_pim << " cycles (" << bpc(t_pim)
         << " B/cycle)  gemv pass " << ok_pim << "/" << output_dim << endl;
    cout << "  staged       : " << setw(9) << t_read + t_write << " cycles (read " << t_read
         << " + write " << t_write << ")  gemv pass " << ok_staged << "/" << output_dim
         << endl;
    cout << "  pipelined    : " << setw(9) << t_pipe << " cycles" << endl;
    cout << "  gemv         : " << setw(9) << t_gemv << " cycles" << endl;

    EXPECT_EQ(ok_pim, output_dim);
    EXPECT_EQ(ok_staged, output_dim);

    delete d;
}
}  // namespace
