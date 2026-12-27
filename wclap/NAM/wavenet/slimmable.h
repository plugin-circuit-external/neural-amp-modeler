// NeuralAmpModelerCore's NAM/wavenet/slimmable.h with changes for this port, see wclap/NOTES.md. Copyright (c) 2023
// Steven Atkinson, MIT licence.
#pragma once

#include <atomic>
#include <memory>
#include <vector>

#include "NAM/dsp.h"
#include "json.hpp"
#include "NAM/model_config.h"
#include "NAM/slimmable.h"
#include "NAM/wavenet/model.h"
#include "../retiring.h"

namespace nam
{
namespace slimmable_wavenet
{

/// \brief A WaveNet model that supports per-layer-array dynamic channel reduction
///
/// Stores the full WaveNet LayerArrayParams and weights. Each layer array has its
/// own allowed_channels list (from the "slimmable" config field). On SetSlimmableSize(),
/// maps the ratio to a channel count per array, extracts a weight subset, builds
/// modified LayerArrayParams, and constructs a replacement WaveNet published to a staging
/// slot. process() takes it from there before DSP and leaves the old one in another slot,
/// which DeleteRetired() empties, so that nothing is freed on the audio thread.
/// Not named SlimmableWavenet, as wavenet/model.cpp sees the core library's class.
class RetiringSlimmableWavenet : public DSP, public SlimmableModel, public RetiringModel
{
public:
  /// \param original_params Full-size LayerArrayParams from parse_config_json
  /// \param per_array_allowed_channels Per-array sorted allowed channel counts (empty = non-slimmable)
  /// \param in_channels WaveNet input channels
  /// \param head_scale WaveNet head scale
  /// \param with_head WaveNet head flag
  /// \param condition_dsp_json JSON for rebuilding condition_dsp (nullptr if none)
  /// \param full_weights Full weight vector for the max-channel model
  /// \param expected_sample_rate Expected sample rate
  RetiringSlimmableWavenet(std::vector<wavenet::LayerArrayParams> original_params,
                           std::vector<std::vector<int>> per_array_allowed_channels, int in_channels, float head_scale,
                           bool with_head, nlohmann::json condition_dsp_json, std::vector<float> full_weights,
                           double expected_sample_rate);
  ~RetiringSlimmableWavenet() override;

  void process(NAM_SAMPLE** input, NAM_SAMPLE** output, const int num_frames) override;
  void prewarm() override;
  void prewarm(const NAM_SAMPLE* constantInput, NAM_SAMPLE* constantOutput = nullptr) override;
  void Reset(const double sampleRate, const int maxBufferSize) override;
  void SetPrewarmOnReset(const bool prewarmOnReset) override;
  void SetSlimmableSize(const double val) override;
  std::vector<double> GetSlimmableSizeBreakpoints() const override;
  void DeleteRetired() override;

protected:
  int GetPrewarmSamples() override { return 0; }

private:
  std::vector<wavenet::LayerArrayParams> _original_params;
  std::vector<std::vector<int>> _per_array_allowed_channels;
  int _in_channels;
  float _head_scale;
  bool _with_head;
  nlohmann::json _condition_dsp_json;
  std::vector<float> _full_weights;
  std::unique_ptr<DSP> _active_model;

  /// Whoever exchanges one of these for nullptr owns it
  std::atomic<DSP*> _pending{nullptr};
  std::atomic<DSP*> _retired{nullptr};

  /// Only for SetSlimmableSize(): the sizes of the newest model and of the one that plays until process() takes it
  std::vector<int> _wanted_channels, _playing_channels;
  int _current_buffer_size = 0;
  double _current_sample_rate = 0.0;

  std::vector<int> _get_channels_for_slimmable_size(const double val) const;
  std::unique_ptr<DSP> _create_wavenet_for_channels(const std::vector<int>& target_channels);
  void _stage_rebuild_model(const std::vector<int>& target_channels);
  void _take_pending();
};

// Config / registration

struct SlimmableWavenetConfig : public ModelConfig
{
  nlohmann::json raw_config;
  double sample_rate;

  std::unique_ptr<DSP> create(std::vector<float> weights, double sampleRate) override;
};

std::unique_ptr<ModelConfig> create_config(const nlohmann::json& config, double sampleRate);

} // namespace slimmable_wavenet
} // namespace nam
