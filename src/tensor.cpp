#include "tge/tensor.hpp"

#include <algorithm>
#include <sstream>
#include <stdexcept>

namespace tge {

std::size_t numel(const Shape& shape) {
  std::size_t total = 1;
  for (std::size_t dim : shape) total *= dim;
  return total;
}

Strides contiguous_strides(const Shape& shape) {
  Strides strides(shape.size());
  std::size_t acc = 1;
  for (std::size_t i = shape.size(); i-- > 0;) {
    strides[i] = acc;
    acc *= shape[i];
  }
  return strides;
}

Tensor::Tensor(Shape shape)
    : shape_(std::move(shape)),
      strides_(contiguous_strides(shape_)),
      offset_(0),
      numel_(::tge::numel(shape_)),
      storage_(std::make_shared<std::vector<float>>(numel_, 0.0f)) {}

Tensor::Tensor(Shape shape, std::vector<float> data) : Tensor(std::move(shape)) {
  if (data.size() != numel_) {
    std::ostringstream msg;
    msg << "Tensor: data has " << data.size() << " elements but shape " << shape_string()
        << " needs " << numel_;
    throw std::invalid_argument(msg.str());
  }
  *storage_ = std::move(data);
}

Tensor::Tensor(Shape shape, Strides strides, std::size_t offset,
               std::shared_ptr<std::vector<float>> storage)
    : shape_(std::move(shape)),
      strides_(std::move(strides)),
      offset_(offset),
      numel_(::tge::numel(shape_)),
      storage_(std::move(storage)) {}

Tensor Tensor::scalar(float value) { return Tensor(Shape{}, std::vector<float>{value}); }

bool Tensor::is_contiguous() const noexcept { return strides_ == contiguous_strides(shape_); }

std::string Tensor::shape_string() const {
  std::ostringstream out;
  out << "[";
  for (std::size_t i = 0; i < shape_.size(); ++i) {
    if (i > 0) out << ", ";
    out << shape_[i];
  }
  out << "]";
  return out.str();
}

std::size_t Tensor::flat_offset(const std::vector<std::size_t>& index) const {
  if (index.size() != rank()) {
    std::ostringstream msg;
    msg << "Tensor::at: index has rank " << index.size() << " but tensor has rank " << rank();
    throw std::invalid_argument(msg.str());
  }
  std::size_t off = offset_;
  for (std::size_t i = 0; i < index.size(); ++i) {
    if (index[i] >= shape_[i]) {
      std::ostringstream msg;
      msg << "Tensor::at: index " << index[i] << " out of bounds for dimension " << i
          << " with size " << shape_[i];
      throw std::out_of_range(msg.str());
    }
    off += index[i] * strides_[i];
  }
  return off;
}

float Tensor::at(const std::vector<std::size_t>& index) const { return (*storage_)[flat_offset(index)]; }

float& Tensor::at(const std::vector<std::size_t>& index) { return (*storage_)[flat_offset(index)]; }

const float* Tensor::raw_data() const noexcept { return storage_->data() + offset_; }

float* Tensor::raw_data() noexcept { return storage_->data() + offset_; }

Tensor Tensor::reshape(Shape new_shape) const {
  if (!is_contiguous()) {
    throw std::invalid_argument(
        "Tensor::reshape: tensor is not contiguous (e.g. after transpose); "
        "call contiguous_copy() first");
  }
  if (::tge::numel(new_shape) != numel_) {
    std::ostringstream msg;
    msg << "Tensor::reshape: cannot reshape " << shape_string() << " (" << numel_
        << " elements) to shape with " << ::tge::numel(new_shape) << " elements";
    throw std::invalid_argument(msg.str());
  }
  // Compute strides from new_shape *before* moving it: argument
  // evaluation order between std::move(new_shape) and a sibling
  // argument that reads new_shape is unspecified, so doing both in
  // one call risks contiguous_strides() seeing an already-moved-from
  // (empty) vector if the compiler evaluates that argument first.
  Strides new_strides = contiguous_strides(new_shape);
  return Tensor(std::move(new_shape), std::move(new_strides), offset_, storage_);
}

Tensor Tensor::transpose(std::size_t dim0, std::size_t dim1) const {
  if (dim0 >= rank() || dim1 >= rank()) {
    std::ostringstream msg;
    msg << "Tensor::transpose: dims (" << dim0 << ", " << dim1 << ") out of range for rank "
        << rank();
    throw std::invalid_argument(msg.str());
  }
  Shape new_shape = shape_;
  Strides new_strides = strides_;
  std::swap(new_shape[dim0], new_shape[dim1]);
  std::swap(new_strides[dim0], new_strides[dim1]);
  return Tensor(std::move(new_shape), std::move(new_strides), offset_, storage_);
}

Tensor Tensor::transpose() const {
  if (rank() != 2) {
    std::ostringstream msg;
    msg << "Tensor::transpose(): no-arg form requires rank 2, got rank " << rank();
    throw std::invalid_argument(msg.str());
  }
  return transpose(0, 1);
}

namespace {

// Walks `shape` in row-major order, calling visit(flat_output_index,
// multi_index) for each element -- shared iteration logic for
// contiguous_copy and the broadcasting elementwise ops in ops.cpp.
template <typename Visit>
void for_each_index(const Shape& shape, Visit&& visit) {
  const std::size_t total = numel(shape);
  std::vector<std::size_t> index(shape.size(), 0);
  for (std::size_t flat = 0; flat < total; ++flat) {
    visit(flat, index);
    for (std::size_t d = shape.size(); d-- > 0;) {
      if (++index[d] < shape[d]) break;
      index[d] = 0;
    }
  }
}

}  // namespace

Tensor Tensor::contiguous_copy() const {
  if (is_contiguous()) {
    Tensor copy(shape_);
    std::copy(raw_data(), raw_data() + numel_, copy.raw_data());
    return copy;
  }
  Tensor result(shape_);
  float* out = result.raw_data();
  for_each_index(shape_, [&](std::size_t flat, const std::vector<std::size_t>& index) {
    out[flat] = at(index);
  });
  return result;
}

Tensor make_broadcast_view(const Tensor& t, const Shape& target_shape) {
  // Aligns t's shape to target_shape's rank from the right (numpy
  // rule), then gives any size-1 (or implicit leading) dimension a
  // stride of 0 so iterating the broadcast view re-reads the same
  // element -- no data is copied to materialize the broadcast.
  Strides view_strides(target_shape.size(), 0);
  const std::size_t rank_diff = target_shape.size() - t.rank();
  for (std::size_t i = 0; i < t.rank(); ++i) {
    std::size_t target_dim = target_shape[rank_diff + i];
    if (t.shape_[i] == target_dim) {
      view_strides[rank_diff + i] = t.strides_[i];
    } else if (t.shape_[i] == 1) {
      view_strides[rank_diff + i] = 0;
    } else {
      std::ostringstream msg;
      msg << "broadcast: cannot broadcast dimension of size " << t.shape_[i] << " to "
          << target_dim;
      throw std::invalid_argument(msg.str());
    }
  }
  return Tensor(target_shape, view_strides, t.offset_, t.storage_);
}

}  // namespace tge
