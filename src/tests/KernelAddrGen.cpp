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

#include <iomanip>

#include "AddressMapping.h"
#include "tests/PIMKernel.h"

unsigned PIMAddrManager::maskByBit(unsigned value, int start, int end)
{
    int length = start - end + 1;
    value = value >> end;
    return value & ((1 << length) - 1);
}

uint64_t PIMAddrManager::addrGen(unsigned chan, unsigned rank, unsigned bankgroup, unsigned bank,
                                 unsigned row, unsigned col)
{
    // Exact inverse of AddrMapping::addressMapping(): fields are listed MSB -> LSB.
    // The flat bank id is bankgroup:bank, which is what Scheme8 decodes (bank bits
    // below bankgroup bits) and what the other schemes decode as a single bank field.
    struct Field
    {
        uint64_t value;
        int width;
    };
    const Field ch{chan + chan_offset_, num_chan_bits_};
    const Field ra{rank, num_rank_bits_};
    const Field ba{((uint64_t)bankgroup << num_bank_bits_) | bank,
                   num_bankgroup_bits_ + num_bank_bits_};
    const Field ro{row, num_row_bits_};
    const Field co{col, num_col_bits_};

    Field fields[5];
    switch (address_mapping_scheme_)
    {
        case Scheme1: fields[0] = ch, fields[1] = ra, fields[2] = ro, fields[3] = co, fields[4] = ba; break;
        case Scheme2: fields[0] = ch, fields[1] = ro, fields[2] = co, fields[3] = ba, fields[4] = ra; break;
        case Scheme3: fields[0] = ch, fields[1] = ra, fields[2] = ba, fields[3] = co, fields[4] = ro; break;
        case Scheme4: fields[0] = ch, fields[1] = ra, fields[2] = ba, fields[3] = ro, fields[4] = co; break;
        case Scheme5: fields[0] = ch, fields[1] = ro, fields[2] = co, fields[3] = ra, fields[4] = ba; break;
        case Scheme6: fields[0] = ch, fields[1] = ro, fields[2] = ba, fields[3] = ra, fields[4] = co; break;
        case Scheme7: fields[0] = ro, fields[1] = co, fields[2] = ra, fields[3] = ba, fields[4] = ch; break;
        case Scheme8: fields[0] = ra, fields[1] = ro, fields[2] = co, fields[3] = ba, fields[4] = ch; break;
        default:
            cerr << "Fatal: Not supported address scheme for PIM controller" << endl;
            return 0;
    }

    uint64_t addr = 0;
    for (const Field& f : fields)
    {
        addr <<= f.width;
        addr |= f.value & ((1ull << f.width) - 1);
    }
    addr <<= num_offset_bits_;
    return addr;
}

uint64_t PIMAddrManager::addrGenSafe(unsigned chan, unsigned rank, unsigned bankgroup,
                                     unsigned bank, unsigned& row, unsigned& col)
{
    while (col >= num_cols_per_bl_)
    {
        row++;
        col -= (num_cols_per_bl_);
    }

    if (row >= num_rows_)
    {
        cerr << "row overflow" << endl;
    }
    return addrGen(chan, rank, bankgroup, bank, row, col);
}
