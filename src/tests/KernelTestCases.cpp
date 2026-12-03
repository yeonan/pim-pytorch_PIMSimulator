/***************************************************************************************************
 * Copyright (C) 2021 Samsung Electronics Co. LTD
 *
 * This software is a property of Samsung Electronics.
 * No part of this software, either material or conceptual may be copied or distributed,
 * transmitted, transcribed, stored in a retrieval system, or translated into any human
 * or computer language in any form by any means,electronic, mechanical, manual or otherwise,
 * or disclosed to third parties without the express written permission of Samsung Electronics.
 * (Use of the Software is restricted to non-commercial, personal or academic, research purpose
 * only)
 **************************************************************************************************/

#include "tests/KernelTestCases.h"

#include <iomanip>
#include <sstream>

#include "gtest/gtest.h"
#include "tests/PIMKernel.h"

/*
 * PIMKernelTest:
 * functionality test for PIM Kernel function
 */

using namespace DRAMSim;

TEST_F(PIMKernelFixture, gemv_tree)
{
    shared_ptr<PIMKernel> kernel = make_pim_kernel();

    uint32_t batch_size = 1;
    uint32_t output_dim = 4096;
    uint32_t input_dim = 1024;

    DataDim *dim_data = new DataDim(KernelType::GEMVTREE, batch_size, output_dim, input_dim, true);
    dim_data->printDim(KernelType::GEMVTREE);

    int numInputTile = ceil((double)dim_data->weight_npbst_.bShape[1] / (double)8);

    result_ = new BurstType[output_dim * numInputTile];
    reduced_result_ = new BurstType[output_dim / 16];

    kernel->preloadGemv(&dim_data->weight_npbst_);
    kernel->executeGemv(&dim_data->weight_npbst_, &dim_data->input_npbst_, true);
    unsigned end_col = kernel->getResultColGemv(dim_data->dimTobShape(input_dim), output_dim);
    kernel->readResult(result_, pimBankType::ODD_BANK, output_dim * numInputTile, 0, 0, end_col);
    kernel->runPIM();

    fp16 *temp_fp16 = new fp16[numInputTile];

    for (int i = 0; i < output_dim; i++)
    {
        kernel->adderTree(&result_[i], output_dim, numInputTile, 0, temp_fp16);
        EXPECT_FP16_EQ(temp_fp16[0], dim_data->output_npbst_.getBurst(0).fp16Data_[i]);
        reduced_result_[i / 16].fp16Data_[i % 16] = temp_fp16[0];
    }

    delete[] result_;
    delete[] reduced_result_;
    delete[] temp_fp16;
    delete dim_data;
}

TEST_F(PIMKernelFixture, gemv)
{
    shared_ptr<PIMKernel> kernel = make_pim_kernel();

    uint32_t batch_size = 1;
    uint32_t output_dim = 4096;
    uint32_t input_dim = 1024;

    DataDim *dim_data = new DataDim(KernelType::GEMV, batch_size, output_dim, input_dim, true);
    dim_data->printDim(KernelType::GEMV);

    reduced_result_ = new BurstType[dim_data->dimTobShape(output_dim)];
    result_ = getResultPIM(KernelType::GEMV, dim_data, kernel, result_);

    testStatsClear();
    expectAccuracy(KernelType::GEMV, output_dim, dim_data->output_npbst_,
                   dim_data->getNumElementsPerBlocks());

    delete[] result_;
    delete[] reduced_result_;
    delete dim_data;
}

/*
 * GEMV / ADD on a chosen range of physical channels of one 64ch HBM-PIM.
 * Kernels in the same scenario share one memory system and run concurrently.
 * Prints cycles and accuracy for each scenario.
 */
TEST_F(PIMKernelFixture, gemv_add_split)
{
    const uint32_t gemv_out_dim = 4096, gemv_in_dim = 1024;
    const uint32_t add_dim = 1024 * 1024;
    const int add_in0_row = 0, add_in1_row = 128, add_out_row = 256;

    struct Scenario
    {
        const char* name;
        int gemv_chans, gemv_offset;  // gemv_chans == 0: no GEMV
        int add_chans, add_offset;    // add_chans == 0: no ADD
    };
    vector<Scenario> scenarios{
        {"GEMV 1ch (ch0)", 1, 0, 0, 0},
        {"ADD 1ch (ch0)", 0, 0, 1, 0},
        {"GEMV 64ch", 64, 0, 0, 0},
        {"ADD 64ch", 0, 0, 64, 0},
        {"GEMV 32ch (ch0-31)", 32, 0, 0, 0},
        {"ADD 32ch (ch32-63)", 0, 0, 32, 32},
        {"GEMV ch0-31 + ADD ch32-63", 32, 0, 32, 32},
    };

    auto make_mem = []() {
        return make_shared<MultiChannelMemorySystem>("ini/HBM2_samsung_2M_16B_x64.ini",
                                                     "system_hbm_64ch.ini", ".", "example_app",
                                                     256 * 64 * 2);
    };

    // the memory system loads the config that DataDim reads, so create one first
    auto first_mem = make_mem();
    DataDim* gemv_data = new DataDim(KernelType::GEMV, 1, gemv_out_dim, gemv_in_dim, true);
    DataDim* add_data = new DataDim(KernelType::ADD, 1, add_dim, add_dim, true);
    gemv_data->printDim(KernelType::GEMV);
    add_data->printDim(KernelType::ADD);
    const uint32_t add_bsts = add_data->dimTobShape(add_dim);

    BurstType* gemv_result = new BurstType[gemv_out_dim];
    BurstType* add_result = new BurstType[add_bsts];
    reduced_result_ = new BurstType[gemv_data->dimTobShape(gemv_out_dim)];

    vector<string> report;
    for (auto& s : scenarios)
    {
        auto mem = first_mem ? first_mem : make_mem();
        first_mem.reset();
        shared_ptr<PIMKernel> gemv_k, add_k, driver;

        if (s.gemv_chans > 0)
        {
            gemv_k = make_shared<PIMKernel>(mem, s.gemv_chans, 1, s.gemv_offset);
            gemv_k->preloadGemv(&gemv_data->weight_npbst_);
            gemv_k->executeGemv(&gemv_data->weight_npbst_, &gemv_data->input_npbst_, false);
            unsigned end_col =
                gemv_k->getResultColGemv(gemv_data->dimTobShape(gemv_in_dim), gemv_out_dim);
            gemv_k->readResult(gemv_result, pimBankType::ODD_BANK, gemv_out_dim, 0, 0, end_col);
            driver = gemv_k;
        }
        if (s.add_chans > 0)
        {
            add_k = make_shared<PIMKernel>(mem, s.add_chans, 1, s.add_offset);
            add_k->preloadNoReplacement(&add_data->input_npbst_, add_in0_row, 0);
            add_k->preloadNoReplacement(&add_data->input1_npbst_, add_in1_row, 0);
            add_k->executeEltwise(add_bsts, pimBankType::ALL_BANK, KernelType::ADD, add_in0_row,
                                  add_out_row, add_in1_row);
            add_k->readData(add_result, add_bsts, add_out_row, 0);
            if (!driver)
                driver = add_k;
        }
        driver->runPIM();  // drives the shared memory system until every kernel finishes

        stringstream ss;
        ss << "  " << left << setw(28) << s.name << " cycles " << right << setw(9)
           << driver->getCycle();
        if (gemv_k)
        {
            testStatsClear();
            result_ = gemv_result;
            expectAccuracy(KernelType::GEMV, gemv_out_dim, gemv_data->output_npbst_,
                           gemv_data->getNumElementsPerBlocks());
            ss << " | GEMV pass " << testStats.getNumPassed() << "/" << gemv_out_dim;
        }
        if (add_k)
        {
            testStatsClear();
            result_ = add_result;
            expectAccuracy(KernelType::ADD, add_bsts, add_data->output_npbst_);
            ss << " | ADD pass " << testStats.getNumPassed() << "/" << add_dim;
        }
        report.push_back(ss.str());
        cout << report.back() << endl;
    }

    cout << endl << "> Summary" << endl;
    for (auto& r : report) cout << r << endl;

    delete[] gemv_result;
    delete[] add_result;
    delete[] reduced_result_;
    delete gemv_data;
    delete add_data;
}

TEST_F(PIMKernelFixture, mul)
{
    shared_ptr<PIMKernel> kernel = make_pim_kernel();

    uint32_t batch_size = 1;
    uint32_t output_dim = 1024 * 1024;
    uint32_t input_dim = output_dim;

    DataDim *dim_data = new DataDim(KernelType::MUL, batch_size, output_dim, input_dim, true);
    dim_data->printDim(KernelType::MUL);

    result_ = getResultPIM(KernelType::MUL, dim_data, kernel, result_);
    kernel->runPIM();

    testStatsClear();
    expectAccuracy(KernelType::MUL, dim_data->dimTobShape(output_dim), dim_data->output_npbst_);

    delete[] result_;
    delete dim_data;
}

TEST_F(PIMKernelFixture, add)
{
    shared_ptr<PIMKernel> kernel = make_pim_kernel();

    uint32_t batch_size = 1;
    uint32_t output_dim = 1024 * 1024;
    uint32_t input_dim = output_dim;

    DataDim *dim_data = new DataDim(KernelType::ADD, batch_size, output_dim, input_dim, true);
    dim_data->printDim(KernelType::ADD);

    result_ = getResultPIM(KernelType::ADD, dim_data, kernel, result_);
    kernel->runPIM();

    testStatsClear();
    expectAccuracy(KernelType::ADD, dim_data->dimTobShape(output_dim), dim_data->output_npbst_);

    delete[] result_;
    delete dim_data;
}

TEST_F(PIMKernelFixture, relu)
{
    shared_ptr<PIMKernel> kernel = make_pim_kernel();
    uint32_t output_dim = 1024 * 1024;
    uint32_t input_dim = output_dim;

    DataDim *dim_data = new DataDim(KernelType::RELU, 1, output_dim, input_dim, true);
    dim_data->printDim(KernelType::RELU);

    result_ = getResultPIM(KernelType::RELU, dim_data, kernel, result_);
    kernel->runPIM();

    testStatsClear();
    expectAccuracy(KernelType::RELU, dim_data->dimTobShape(output_dim), dim_data->output_npbst_);

    delete[] result_;
    delete dim_data;
}
