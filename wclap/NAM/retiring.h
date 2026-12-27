#pragma once

namespace nam
{

/// \brief Interface for models that replace a part of themselves while they play
///
/// process() can't free what it has replaced and keeps it. Until DeleteRetired() is called, nothing else is replaced.
class RetiringModel
{
public:
  virtual ~RetiringModel() = default;

  /// \brief Delete what process() has replaced. Thread-safe, not real-time safe.
  virtual void DeleteRetired() = 0;
};

} // namespace nam
