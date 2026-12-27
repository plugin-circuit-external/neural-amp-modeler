#pragma once

#include <algorithm>

#include <Eigen/Dense>

namespace nam
{

/// \brief result += weight * input, or result = weight * input, without memory from the heap
///
/// Eigen copies both sides in blocks and takes memory for a block above EIGEN_STACK_ALLOCATION_LIMIT from the heap,
/// in the wasm build with 128 channels, but not yet with 64. Here the blocks have fewer rows and columns then.
/// They are cut in the same places along the sums, so that the result stays the same to the last bit.
template <bool add, typename Result, typename Weight, typename Input>
void product(Result&& result, const Weight& weight, const Input& input)
{
  using namespace Eigen::internal;
  using Eigen::Index;
  using Traits = gebp_traits<float, float>;
  constexpr Index limit = EIGEN_STACK_ALLOCATION_LIMIT / sizeof(float);
  const Index rows = weight.rows(), cols = input.cols(), depth = weight.cols();

  // With one row or column Eigen calculates in another way, without blocks
  if (rows == 1 || cols == 1 || std::max(rows, cols) * depth <= limit)
  {
    if constexpr (add)
      result.noalias() += weight * input;
    else
      result.noalias() = weight * input;
    return;
  }

  struct Blocks : level3_blocking<float, float>
  {
    Blocks(Index rows, Index cols, Index depth)
    {
      m_kc = depth;
      m_mc = rows;
      m_nc = cols;
      computeProductBlockingSizes<float, float>(m_kc, m_mc, m_nc);
      const Index most = limit / m_kc;
      m_mc = std::min(m_mc, most - most % Traits::mr);
      m_nc = std::min(m_nc, most - most % Traits::nr);
    }
  } blocks(rows, cols, depth);

  if constexpr (!add)
    result.setZero();
  general_matrix_matrix_product<Index, float, Eigen::ColMajor, false, float, Eigen::ColMajor, false, Eigen::ColMajor,
                                1>::run(rows, cols, depth, weight.data(), weight.outerStride(), input.data(),
                                        input.outerStride(), result.data(), 1, result.outerStride(), 1.0f, blocks);
}

} // namespace nam
