// Assemble the bulk rows of the clean Reissner–Nordström preconditioner, which
// approximates the background equations on a radial and transverse strip.
//
// For longitudinal wave number k, the strip operator is A0 + ik A1 - k² A2,
// and each call builds one coefficient matrix in compressed sparse row format.
// Python supplies the local equation coefficients and derivative stencils, then
// replaces the boundary and patch interface rows before factoring each Fourier mode

#include <cstdint>

namespace {

using Index = std::int64_t;

struct Stencil {
    // Offsets select the indices and derivative weights for each node's patch
    const Index* offsets;
    const Index* indices;
    const double* first;
    const double* second;
};

struct Entries {
    Index* columns;
    double* data;
    Index count = 0;

    // Omitting zeros keeps the sparse matrices small before factorization
    void add(Index column, double value) {
        if (value != 0) {
            columns[count] = column;
            data[count] = value;
            ++count;
        }
    }
};

void add_derivatives(const Stencil& stencil, Index node, Index base, Index stride,
                     double first, double second, double& center, Entries& entries) {
    // The center also receives a local term and a contribution from the other axis
    for (Index k = stencil.offsets[node]; k < stencil.offsets[node + 1]; ++k) {
        double value = first * stencil.first[k] + second * stencil.second[k];
        Index column = stencil.indices[k];
        if (column == node) {
            center += value;
        } else {
            entries.add(base + stride * column, value);
        }
    }
}

}

// Coefficients are contiguous in radial node, equation, field, derivative order,
// and each packed weight array holds first derivatives followed by second derivatives
// The caller allocates CSR storage for every enabled field pair and its stencil entries
extern "C" void holograpy_assemble_rn_bulk(
    Index nr, Index ny, int power, const double* coefficients, const std::uint8_t* fields,
    const Index* radial_offsets, const Index* radial_indices, const double* radial_weights,
    const Index* transverse_offsets, const Index* transverse_indices,
    const double* transverse_weights, Index* offsets, Index* columns, double* data
) {
    constexpr int field_count = 8;
    constexpr int coefficient_count = 10;
    // The clean RN coefficients for the local field, x derivative and xx derivative
    // give the diagonal contributions to A0, A1 and A2 respectively
    constexpr int center_coefficient[] = {0, 2, 5};
    const Index points = nr * ny;
    const Stencil radial{radial_offsets, radial_indices, radial_weights,
                         radial_weights + radial_offsets[nr]};
    const Stencil transverse{transverse_offsets, transverse_indices, transverse_weights,
                              transverse_weights + transverse_offsets[ny]};
    Entries entries{columns, data};
    Index row = 0;
    offsets[row] = 0;
    // Rows and columns use field-major order, with transverse position varying fastest
    for (int equation = 0; equation < field_count; ++equation) {
        for (Index i = 0; i < nr - 1; ++i) {
            for (Index j = 0; j < ny; ++j) {
                for (int field = 0; field < field_count; ++field) {
                    Index pair = equation * field_count + field;
                    // The preconditioner can drop couplings between selected field blocks
                    if (!fields[pair]) {
                        continue;
                    }
                    const double* terms = coefficients + (i * field_count * field_count + pair)
                                                         * coefficient_count;
                    double center = terms[center_coefficient[power]];
                    const Index base = field * points;
                    // Mixed derivatives vanish for clean RN, leaving radial and transverse
                    // stencil contributions only in the wave-number-independent matrix
                    if (power == 0) {
                        // The stencils share only the center, whose constant, radial, then
                        // transverse contributions follow the Python assembly order
                        add_derivatives(radial, i, base + j, ny, terms[1], terms[4], center, entries);
                        add_derivatives(transverse, j, base + i * ny, 1, terms[3], terms[6],
                                        center, entries);
                    }
                    entries.add(base + i * ny + j, center);
                }
                offsets[++row] = entries.count;
            }
        }
        // Python inserts the AdS boundary row after building the bulk matrix
        for (Index j = 0; j < ny; ++j) {
            offsets[++row] = entries.count;
        }
    }
}
