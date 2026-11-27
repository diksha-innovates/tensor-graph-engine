#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace tge {

using Shape = std::vector<std::size_t>;
using Strides = std::vector<std::size_t>;

// A CPU float32 tensor with shape/strides views over shared storage.
//
// Storage is a single contiguous std::vector<float> owned by a
// shared_ptr, so views (reshape/transpose) that don't need to copy
// data just construct a new Tensor with different shape/strides/
// offset pointing at the *same* storage -- the last Tensor referencing
// a given storage block frees it automatically (shared_ptr refcount),
// never earlier (no dangling views) and never both at once (no
// double-free): ordinary RAII, not anything tensor-specific.
//
// Row-major (C order) is the only layout ever *constructed* fresh;
// transpose() produces a non-contiguous view by permuting strides
// without touching data, which is why strides are tracked explicitly
// rather than always derived from shape.
class Tensor {
 public:
  // Fresh, contiguous, zero-initialized storage.
  explicit Tensor(Shape shape);

  // Fresh, contiguous storage initialized from `data` (copied). Throws
  // std::invalid_argument if data.size() doesn't match the shape's
  // element count.
  Tensor(Shape shape, std::vector<float> data);

  // Scalar (rank-0) convenience constructor.
  static Tensor scalar(float value);

  std::size_t rank() const noexcept { return shape_.size(); }
  const Shape& shape() const noexcept { return shape_; }
  const Strides& strides() const noexcept { return strides_; }
  std::size_t numel() const noexcept { return numel_; }

  // True if this tensor's strides describe a standard row-major,
  // gap-free layout over its own storage (not necessarily the *whole*
  // underlying storage block, e.g. a slice could still be internally
  // contiguous, but this project never constructs slices, only
  // reshape/transpose views, so "contiguous" here always means
  // "default row-major strides for this shape").
  bool is_contiguous() const noexcept;

  // Element access via a multi-index (length must equal rank()).
  float at(const std::vector<std::size_t>& index) const;
  float& at(const std::vector<std::size_t>& index);

  // Reads/writes the flat data buffer directly (respecting this
  // tensor's own offset, but NOT strides) -- only valid to use
  // positionally when is_contiguous() is true. Mainly for I/O
  // (tensor_json.cpp) and tests.
  const float* raw_data() const noexcept;
  float* raw_data() noexcept;

  // A view over the same storage with a new shape. Requires
  // is_contiguous() and that the new shape has the same element
  // count; throws std::invalid_argument otherwise. This project does
  // not implicitly copy to satisfy a reshape of a non-contiguous
  // tensor (e.g. after transpose) -- call contiguous_copy() first.
  Tensor reshape(Shape new_shape) const;

  // A strided view with two axes' shape/stride entries swapped; no
  // data is copied or moved. The result is generally non-contiguous.
  Tensor transpose(std::size_t dim0, std::size_t dim1) const;
  Tensor transpose() const;  // rank-2 convenience: transpose(0, 1)

  // A fresh contiguous copy of this tensor's logical contents (walks
  // shape/strides, so correct for any view, contiguous or not).
  Tensor contiguous_copy() const;

  std::string shape_string() const;

 private:
  Tensor(Shape shape, Strides strides, std::size_t offset,
         std::shared_ptr<std::vector<float>> storage);

  std::size_t flat_offset(const std::vector<std::size_t>& index) const;

  Shape shape_;
  Strides strides_;
  std::size_t offset_ = 0;
  std::size_t numel_ = 0;
  std::shared_ptr<std::vector<float>> storage_;

  friend Tensor make_broadcast_view(const Tensor& t, const Shape& target_shape);
};

// Default row-major strides for a shape (element units, not bytes).
Strides contiguous_strides(const Shape& shape);

std::size_t numel(const Shape& shape);

}  // namespace tge
