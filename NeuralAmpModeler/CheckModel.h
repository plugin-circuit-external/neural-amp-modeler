#pragma once

// What the core library takes from a damaged .nam file without a word, checked before it builds the model: it reads the
// weights before it compares their number, takes any size and dilation, and calls itself for models inside of models.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "../NeuralAmpModelerCore/NAM/get_dsp.h"
#include "../NeuralAmpModelerCore/NAM/nam_file.h"

namespace check_model
{
struct ModelFacts
{
  int inputs = 1;
  int outputs = 1;
  // Clearing the model means to run it with silence, since its prewarm() would allocate
  bool runToClear = false;
  // How many samples it remembers at most, 0 if that is unknown
  int64_t history = 0;
};

using Json = nlohmann::json;

[[noreturn]] inline void Refuse(const std::string& reason)
{ throw std::runtime_error("The model is damaged: " + reason + "."); }

inline const Json& Get(const Json& object, const char* key)
{
  if (!object.is_object() || !object.contains(key))
    Refuse(std::string("\"") + key + "\" is missing");
  return object.at(key);
}

inline int ToInteger(const Json& value, const char* key, const int lowest, const int highest)
{
  const double number = value.is_number() ? value.get<double>() : std::numeric_limits<double>::quiet_NaN();
  if (!(number >= lowest && number <= highest) || number != std::floor(number))
    Refuse(std::string("\"") + key + "\" is out of range");
  return static_cast<int>(number);
}

inline int Integer(const Json& object, const char* key, const int lowest, const int highest)
{ return ToInteger(Get(object, key), key, lowest, highest); }

inline int Integer(const Json& object, const char* key, const int lowest, const int highest, const int other)
{ return object.contains(key) ? Integer(object, key, lowest, highest) : other; }

inline const Json& Array(const Json& object, const char* key, const size_t most)
{
  const Json& array = Get(object, key);
  if (!array.is_array() || array.empty() || array.size() > most)
    Refuse(std::string("\"") + key + "\" isn't a list of 1 to " + std::to_string(most) + " elements");
  return array;
}

constexpr int kMaxChannels = 4096;
constexpr int kMaxKernel = 1 << 16;
constexpr int64_t kMaxHistory = 1 << 20; // Samples, 22 s at 48 kHz
constexpr int64_t kMaxHistoryValues = 1 << 25; // Samples times channels
constexpr int kMaxModelsInModels = 8;
constexpr int kMaxBrackets = 64;

// A convolution's weights, those of 1x1 have a kernel of 1.
inline int64_t Convolution(const int64_t in, const int64_t out, const int64_t kernel, const bool bias,
                           const int64_t groups = 1)
{
  if (in % groups != 0 || out % groups != 0)
    Refuse("channels can't be divided by \"groups\"");
  return in * out / groups * kernel + (bias ? out : 0);
}

// Behind a gate, the library reads a PReLU's slope for each channel. Elsewhere it takes them in turn.
inline void CheckActivation(const Json& activation, const int slopesNeeded = 1)
{
  const Json& type = activation.is_string() ? activation : Get(activation, "type");
  if (type != "PReLU")
    return;
  const bool isList =
    activation.is_object() && !activation.contains("negative_slope") && activation.contains("negative_slopes");
  if (slopesNeeded > (isList ? static_cast<int>(Array(activation, "negative_slopes", kMaxChannels).size()) : 1))
    Refuse("a PReLU has too few slopes");
}

inline ModelFacts CheckModel(const Json& model, int modelsAround = 0);

inline ModelFacts CheckLinear(const Json& config, const size_t numWeights)
{
  ModelFacts facts;
  const int64_t length = Integer(config, "receptive_field", 1, std::numeric_limits<int>::max());
  facts.inputs = Integer(config, "in_channels", 1, kMaxChannels, 1);
  facts.outputs = Integer(config, "out_channels", 1, kMaxChannels, 1);
  Get(config, "bias");
  if (static_cast<uint64_t>(length) > numWeights) // The library compares the exact number itself
    Refuse("it has too few weights");
  facts.history = length;
  return facts;
}

inline ModelFacts CheckLSTM(const Json& config, const size_t numWeights)
{
  ModelFacts facts;
  const int64_t layers = Integer(config, "num_layers", 0, 256);
  const int64_t hidden = Integer(config, "hidden_size", 1, kMaxChannels);
  facts.inputs = Integer(config, "in_channels", 1, kMaxChannels, 1);
  facts.outputs = Integer(config, "out_channels", 1, kMaxChannels, 1);
  const int64_t in = Integer(config, "input_size", facts.inputs, facts.inputs);
  int64_t needed = facts.outputs * (hidden + 1);
  for (int64_t i = 0; i < layers; i++) // Matrix, bias, hidden state and cell state
    needed += 4 * hidden * ((i == 0 ? in : hidden) + hidden) + 4 * hidden + 2 * hidden;
  if (numWeights < static_cast<uint64_t>(needed))
    Refuse("it has too few weights");
  facts.runToClear = true;
  return facts;
}

inline ModelFacts CheckConvNet(const Json& config, const size_t numWeights)
{
  ModelFacts facts;
  const int channels = Integer(config, "channels", 1, kMaxChannels);
  const int groups = Integer(config, "groups", 1, kMaxChannels, 1);
  const bool batchnorm = Get(config, "batchnorm").get<bool>();
  facts.inputs = Integer(config, "in_channels", 1, kMaxChannels, 1);
  facts.outputs = Integer(config, "out_channels", 1, kMaxChannels, 1);
  CheckActivation(Get(config, "activation"));
  int64_t needed = Convolution(channels, facts.outputs, 1, true);
  int in = facts.inputs;
  for (const Json& dilation : Array(config, "dilations", 1024))
  {
    facts.history += ToInteger(dilation, "dilations", 1, static_cast<int>(kMaxHistory));
    needed += Convolution(in, channels, 2, !batchnorm, groups) + (batchnorm ? 4 * channels + 1 : 0);
    in = channels;
  }
  if (facts.history > kMaxHistory || facts.history * channels > kMaxHistoryValues)
    Refuse("its dilations are too large");
  if (numWeights != static_cast<uint64_t>(needed))
    Refuse("it has " + std::to_string(numWeights) + " weights instead of " + std::to_string(needed));
  return facts;
}

// One of the layer arrays.
struct WaveNetArray
{
  int input = 0, channels = 0, headInput = 0, headOutput = 0;
  bool hasHead1x1 = false, hasFilmGroups = false;
  int64_t weights = 0, history = 0, historyValues = 0;
};

inline WaveNetArray CheckWaveNetArray(const Json& layer, const int conditionSize)
{
  WaveNetArray array;
  const Json& dilations = Array(layer, "dilations", 1024);
  const size_t numLayers = dilations.size();
  array.input = Integer(layer, "input_size", 1, kMaxChannels);
  array.channels = Integer(layer, "channels", 1, kMaxChannels);
  const int bottleneck = Integer(layer, "bottleneck", 1, kMaxChannels, array.channels);
  Integer(layer, "condition_size", conditionSize, conditionSize);
  const int groupsInput = Integer(layer, "groups_input", 1, kMaxChannels, 1);
  const int groupsMixin = Integer(layer, "groups_input_mixin", 1, kMaxChannels, 1);

  // The library reads these keys, even if the convolution isn't active
  bool layer1x1 = true;
  int groupsLayer1x1 = 1;
  if (layer.contains("layer1x1"))
  {
    layer1x1 = Get(layer["layer1x1"], "active").get<bool>();
    groupsLayer1x1 = Integer(layer["layer1x1"], "groups", 1, kMaxChannels);
  }
  int head1x1Out = array.channels, groupsHead1x1 = 1;
  if (layer.contains("head1x1"))
  {
    array.hasHead1x1 = Get(layer["head1x1"], "active").get<bool>();
    head1x1Out = Integer(layer["head1x1"], "out_channels", 1, kMaxChannels);
    groupsHead1x1 = Integer(layer["head1x1"], "groups", 1, kMaxChannels);
  }
  array.headInput = array.hasHead1x1 ? head1x1Out : bottleneck;

  int headKernel = 1, headDilation = 1;
  bool headBias = false;
  if (layer.contains("head") && !layer["head"].is_null())
  {
    const Json& head = layer["head"];
    array.headOutput = Integer(head, "out_channels", 1, kMaxChannels);
    headKernel = Integer(head, "kernel_size", 1, kMaxKernel);
    headDilation = Integer(head, "head_dilation", 1, static_cast<int>(kMaxHistory), 1);
    headBias = Get(head, "bias").get<bool>();
  }
  else
  {
    array.headOutput = Integer(layer, "head_size", 1, kMaxChannels);
    headBias = Get(layer, "head_bias").get<bool>();
  }

  // Either one value for all layers or a list
  const auto ofLayer = [&](const Json& value, const char* key, const size_t i) -> const Json& {
    if (value.is_array() && value.size() != numLayers)
      Refuse(std::string("\"") + key + "\" has the wrong length");
    return value.is_array() ? value[i] : value;
  };

  const auto film = [&](const char* key, const int64_t channels) -> int64_t {
    if (!layer.contains(key) || layer[key] == false)
      return 0;
    const bool active = layer[key].value("active", true);
    const int groups = Integer(layer[key], "groups", 1, kMaxChannels, 1);
    array.hasFilmGroups = array.hasFilmGroups || (active && groups > 1);
    return active ? Convolution(conditionSize, (layer[key].value("shift", true) ? 2 : 1) * channels, 1, true, groups)
                  : 0;
  };

  const auto remember = [&](const int64_t samples, const int channels) {
    array.history += samples;
    array.historyValues += samples * channels;
  };

  array.weights += Convolution(array.input, array.channels, 1, false);
  for (size_t i = 0; i < numLayers; i++)
  {
    const char* kernelKey = layer.contains("kernel_sizes") ? "kernel_sizes" : "kernel_size";
    const int kernel = ToInteger(ofLayer(Get(layer, kernelKey), kernelKey, i), kernelKey, 1, kMaxKernel);
    const int64_t dilation = ToInteger(dilations[i], "dilations", 1, static_cast<int>(kMaxHistory));
    const bool gated = layer.contains("gating_mode") ? ofLayer(layer["gating_mode"], "gating_mode", i) != "none"
                                                     : layer.value("gated", false);
    const int out = gated ? 2 * bottleneck : bottleneck;
    CheckActivation(ofLayer(Get(layer, "activation"), "activation", i), gated ? bottleneck : 1);
    if (gated && layer.contains("secondary_activation"))
      CheckActivation(ofLayer(layer["secondary_activation"], "secondary_activation", i), bottleneck);
    remember(dilation * (kernel - 1), array.channels);

    array.weights += Convolution(array.channels, out, kernel, true, groupsInput)
                     + Convolution(conditionSize, out, 1, false, groupsMixin);
    if (layer1x1)
      array.weights += Convolution(bottleneck, array.channels, 1, true, groupsLayer1x1);
    if (array.hasHead1x1)
      array.weights += Convolution(bottleneck, head1x1Out, 1, true, groupsHead1x1);
    array.weights += film("conv_pre_film", array.channels) + film("conv_post_film", out)
                     + film("input_mixin_pre_film", conditionSize) + film("input_mixin_post_film", out)
                     + film("activation_pre_film", out) + film("activation_post_film", bottleneck)
                     + film("layer1x1_post_film", array.channels) + film("head1x1_post_film", head1x1Out);
  }
  remember(static_cast<int64_t>(headDilation) * (headKernel - 1), array.headInput);
  array.weights += Convolution(array.headInput, array.headOutput, headKernel, headBias);
  return array;
}

inline ModelFacts CheckWaveNet(const Json& outerConfig, const size_t numWeights, const int modelsAround)
{
  const auto slimmable = [](const Json& layer) {
    return layer.is_object() && layer.contains("slimmable") && layer["slimmable"].is_object();
  };
  const Json& outerLayers = Array(outerConfig, "layers", 64);
  const bool isSlimmable = std::any_of(outerLayers.begin(), outerLayers.end(), slimmable);
  const Json& config = isSlimmable && outerConfig.contains("model") ? outerConfig["model"] : outerConfig;
  const Json& layers = Array(config, "layers", 64);

  ModelFacts facts;
  facts.inputs = Integer(config, "in_channels", 1, kMaxChannels, 1);
  Get(config, "head_scale");
  int conditionSize = facts.inputs;
  if (config.contains("condition_dsp") && !config["condition_dsp"].is_null())
  {
    const ModelFacts condition = CheckModel(config["condition_dsp"], modelsAround + 1);
    if (condition.inputs != facts.inputs)
      Refuse("the channels of its models don't fit");
    conditionSize = condition.outputs;
    facts.runToClear = true;
    facts.history = condition.history;
  }

  int64_t needed = 1; // The head's scale
  int64_t historyValues = 0;
  std::optional<WaveNetArray> previous;
  for (const Json& layer : layers)
  {
    const WaveNetArray array = CheckWaveNetArray(layer, conditionSize);
    if (array.input != (previous ? previous->channels : facts.inputs)
        || (previous && (previous->headOutput != array.headInput || previous->headOutput != array.channels)))
      Refuse("the channels of its layers don't fit");
    // The library takes the narrower model's weights as if there were no groups
    if (isSlimmable && array.hasFilmGroups)
      Refuse("this kind of layer can't be slimmed");
    if (slimmable(layer))
    {
      // The narrower model's head would not fit
      if (previous && array.hasHead1x1)
        Refuse("this kind of layer can't be slimmed");
      const Json none = Json::object();
      const Json& kwargs = layer["slimmable"].contains("kwargs") ? layer["slimmable"]["kwargs"] : none;
      if (kwargs.contains("allowed_channels"))
        for (const Json& channels : Array(kwargs, "allowed_channels", kMaxChannels))
          ToInteger(channels, "allowed_channels", 1, array.channels);
    }
    needed += array.weights;
    facts.history += array.history;
    historyValues += array.historyValues;
    previous = array;
  }
  facts.outputs = previous->headOutput;

  if (config.contains("head") && !config["head"].is_null())
  {
    const Json& head = config["head"];
    const int channels = Integer(head, "channels", 1, kMaxChannels);
    const int outputs = Integer(head, "out_channels", 1, kMaxChannels);
    const Json& kernels = Array(head, "kernel_sizes", 64);
    CheckActivation(Get(head, "activation"));
    int in = previous->headOutput;
    for (size_t i = 0; i < kernels.size(); i++)
    {
      const int out = i + 1 == kernels.size() ? outputs : channels;
      const int kernel = ToInteger(kernels[i], "kernel_sizes", 1, kMaxKernel);
      needed += Convolution(in, out, kernel, true);
      facts.history += kernel - 1;
      historyValues += static_cast<int64_t>(kernel - 1) * in;
      in = out;
    }
    facts.outputs = outputs;
  }
  if (facts.history > kMaxHistory || historyValues > kMaxHistoryValues)
    Refuse("its kernels and dilations are too large");
  if (numWeights != static_cast<uint64_t>(needed))
    Refuse("it has " + std::to_string(numWeights) + " weights instead of " + std::to_string(needed));
  return facts;
}

inline void CheckSampleRate(const double rate)
{
  // Zero and less mean unknown
  if (!std::isfinite(rate) || (rate > 0.0 && (rate < 1000.0 || rate > 768000.0)))
    Refuse("its sample rate is out of range");
}

inline ModelFacts CheckModel(const Json& model, const int modelsAround)
{
  if (modelsAround > kMaxModelsInModels)
    Refuse("it has too many models inside of each other");
  const std::string version = Get(model, "version").get<std::string>();
  if (version.size() > 32) // The library's regular expression calls itself for each character
    Refuse("\"version\" is too long");
  const std::string architecture = Get(model, "architecture").get<std::string>();
  const Json& config = Get(model, "config");
  if (model.contains("sample_rate"))
    CheckSampleRate(model["sample_rate"].get<double>());

  const Json& weights = Get(model, "weights");
  if (!weights.is_array())
    Refuse("\"weights\" isn't a list");
  for (const Json& weight : weights)
    if (!weight.is_number() || !std::isfinite(weight.get<float>()))
      Refuse("it has weights that aren't finite numbers");

  if (architecture == "Linear")
    return CheckLinear(config, weights.size());
  if (architecture == "LSTM")
    return CheckLSTM(config, weights.size());
  if (architecture == "ConvNet")
    return CheckConvNet(config, weights.size());
  if (architecture == "WaveNet")
    return CheckWaveNet(config, weights.size(), modelsAround);

  const bool isContainer = architecture == "SlimmableContainer";
  if (!isContainer && architecture != "Sequential")
    Refuse("its architecture \"" + architecture.substr(0, 40) + "\" is unknown");

  ModelFacts all;
  bool first = true;
  for (const Json& entry : Array(config, isContainer ? "submodels" : "models", 256))
  {
    if (isContainer && !Get(entry, "max_value").is_number())
      Refuse("\"max_value\" isn't a number");
    const ModelFacts facts = CheckModel(isContainer ? Get(entry, "model") : entry, modelsAround + 1);
    if (isContainer ? facts.inputs != 1 || facts.outputs != 1 : !first && facts.inputs != all.outputs)
      Refuse("the channels of its models don't fit");
    if (first)
      all.inputs = facts.inputs;
    all.outputs = facts.outputs;
    all.runToClear = all.runToClear || facts.runToClear || !isContainer;
    all.history = isContainer ? std::max(all.history, facts.history) : all.history + facts.history;
    first = false;
  }
  return all;
}

// The parser and the library call themselves for what is inside of brackets.
inline void CheckBrackets(const std::filesystem::path& path)
{
  std::ifstream file(path, std::ios::binary);
  std::vector<char> buffer(1 << 16);
  int depth = 0;
  bool inString = false, escaped = false;
  while (file)
  {
    file.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    for (std::streamsize i = 0; i < file.gcount(); i++)
    {
      const char c = buffer[static_cast<size_t>(i)];
      if (inString)
      {
        if (escaped)
          escaped = false;
        else if (c == '\\')
          escaped = true;
        else if (c == '"')
          inString = false;
      }
      else if (c == '"')
        inString = true;
      else if ((c == '[' || c == '{') && ++depth > kMaxBrackets)
        Refuse("it is nested too deeply");
      else if (c == ']' || c == '}')
        depth--;
    }
  }
}

// In place of nam::get_dsp(path, data), throws if the file is damaged.
inline std::unique_ptr<nam::DSP> Load(const std::filesystem::path& path, nam::dspData& data, ModelFacts& facts)
{
  auto extension = path.extension().string();
  std::transform(extension.begin(), extension.end(), extension.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (extension == ".wav")
  {
    auto model = nam::get_dsp(path, data);
    CheckSampleRate(data.expected_sample_rate);
    if (!std::all_of(data.weights.begin(), data.weights.end(), [](float w) { return std::isfinite(w); }))
      throw std::runtime_error("The impulse response has samples that aren't finite numbers.");
    facts = {};
    return model;
  }
  CheckBrackets(path);
  const Json json = nam::validate_nam_file(path);
  facts = CheckModel(json);
  return nam::get_dsp(json, data);
}
} // namespace check_model
