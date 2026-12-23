// Xenithium · a vector whose resize() leaves new elements of a trivial type unwritten. For a large buffer that is
// filled right after (on several threads): value-initialising it would zero every page on the resizing thread first,
// which for a 4096 x 3072 image's 151 MB of patch values took longer than the parallel fill itself. Left unwritten,
// each page is first touched by the thread that fills it.
#pragma once

#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace xenithium::util {

template <class T>
struct UninitAllocator : std::allocator<T> {
  template <class U>
  struct rebind {
    using other = UninitAllocator<U>;
  };
  UninitAllocator() = default;
  template <class U>
  UninitAllocator(const UninitAllocator<U> &) noexcept {}
  // default-initialise instead of value-initialise: a trivial type is left as allocated
  template <class U>
  void construct(U *p) noexcept(std::is_nothrow_default_constructible_v<U>) {
    ::new (static_cast<void *>(p)) U;
  }
  template <class U, class... Args>
  void construct(U *p, Args &&...args) {
    ::new (static_cast<void *>(p)) U(std::forward<Args>(args)...);
  }
};

template <class T>
  requires std::is_trivially_default_constructible_v<T>
using UninitVector = std::vector<T, UninitAllocator<T>>;

}  // namespace xenithium::util
