#pragma once

#include <algorithm>
#include <string>
#include "../AudioDSPTools/dsp/dsp.h"
#include "../AudioDSPTools/dsp/RecursiveLinearFilter.h"

namespace dsp
{
namespace tone_stack
{
// A filter that can forget its past without allocating.
template <class Filter>
class Clearable : public Filter
{
public:
  void Clear()
  {
    for (auto& channel : this->mInputHistory)
      std::fill(channel.begin(), channel.end(), 0.0);
    for (auto& channel : this->mOutputHistory)
      std::fill(channel.begin(), channel.end(), 0.0);
  }
};

class AbstractToneStack
{
public:
  AbstractToneStack() = default;
  virtual ~AbstractToneStack() = default;
  // Compute in the real-time loop
  virtual DSP_SAMPLE** Process(DSP_SAMPLE** inputs, const int numChannels, const int numFrames) = 0;
  // Any preparation. Call from Reset() in the plugin
  virtual void Reset(const double sampleRate, const int maxBlockSize)
  {
    mSampleRate = sampleRate;
    mMaxBlockSize = maxBlockSize;
  };
  // Forget the sound so far. Can be called on the audio thread.
  virtual void Clear() = 0;
  // Set the various parameters of your tone stack by name.
  // Call this during OnParamChange()
  virtual void SetParam(const std::string name, const double val) = 0;

protected:
  double GetSampleRate() const { return mSampleRate; };
  double mSampleRate = 0.0;
  int mMaxBlockSize = 0;
};

class BasicNamToneStack : public AbstractToneStack
{
public:
  BasicNamToneStack()
  {
    SetParam("bass", 5.0);
    SetParam("middle", 5.0);
    SetParam("treble", 5.0);
  };
  ~BasicNamToneStack() = default;

  DSP_SAMPLE** Process(DSP_SAMPLE** inputs, const int numChannels, const int numFrames) override;
  void Reset(const double sampleRate, const int maxBlockSize) override;
  void Clear() override;
  // :param val: Assumed to be between 0 and 10, 5 is "noon"
  void SetParam(const std::string name, const double val) override;

protected:
  Clearable<recursive_linear_filter::LowShelf> mToneBass;
  Clearable<recursive_linear_filter::Peaking> mToneMid;
  Clearable<recursive_linear_filter::HighShelf> mToneTreble;

  // HACK not DRY w knob defs
  double mBassVal = 5.0;
  double mMiddleVal = 5.0;
  double mTrebleVal = 5.0;
};
}; // namespace tone_stack
}; // namespace dsp
