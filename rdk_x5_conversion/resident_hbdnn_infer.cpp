#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "dnn/hb_dnn.h"
#include "dnn/hb_dnn_ext.h"
#include "dnn/hb_sys.h"

namespace {

struct Options {
  std::string model_file = "models/av_fusion/av_cross_attention_opset11_surgery_kl_calib128.bin";
  std::string model_name = "av_cross_attention_opset11_surgery_kl_calib128";
  std::string audio_bin = "data/av_fusion_sample_013327/audio_f32.bin";
  std::string video_bin = "data/av_fusion_sample_013327/video_f32.bin";
  int loops = 10;
  int warmup = 1;
  bool server = false;
};

void Check(int32_t ret, const std::string &what) {
  if (ret != 0) {
    throw std::runtime_error(what + " failed, ret=" + std::to_string(ret));
  }
}

std::vector<uint8_t> ReadBinary(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("Could not open " + path);
  }
  in.seekg(0, std::ios::end);
  const auto size = in.tellg();
  if (size < 0) {
    throw std::runtime_error("Could not stat " + path);
  }
  std::vector<uint8_t> data(static_cast<size_t>(size));
  in.seekg(0, std::ios::beg);
  if (!data.empty()) {
    in.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(data.size()));
  }
  if (!in) {
    throw std::runtime_error("Could not read all bytes from " + path);
  }
  return data;
}

void PrintShape(const hbDNNTensorShape &shape) {
  std::cout << "[";
  for (int i = 0; i < shape.numDimensions; ++i) {
    if (i) std::cout << ",";
    std::cout << shape.dimensionSize[i];
  }
  std::cout << "]";
}

size_t ElementCount(const hbDNNTensorShape &shape) {
  size_t count = 1;
  for (int i = 0; i < shape.numDimensions; ++i) {
    count *= static_cast<size_t>(shape.dimensionSize[i]);
  }
  return count;
}

void AllocateTensor(hbDNNTensor &tensor, const hbDNNTensorProperties &properties) {
  std::memset(&tensor, 0, sizeof(tensor));
  tensor.properties = properties;
  Check(hbSysAllocCachedMem(&tensor.sysMem[0], properties.alignedByteSize), "hbSysAllocCachedMem");
}

void FreeTensor(hbDNNTensor &tensor) {
  if (tensor.sysMem[0].virAddr != nullptr) {
    hbSysFreeMem(&tensor.sysMem[0]);
    tensor.sysMem[0].virAddr = nullptr;
  }
}

void LoadTensorFile(hbDNNTensor &tensor, const std::string &path) {
  const auto data = ReadBinary(path);
  if (data.size() > tensor.sysMem[0].memSize) {
    throw std::runtime_error(path + " has " + std::to_string(data.size()) +
                             " bytes, tensor memSize is " + std::to_string(tensor.sysMem[0].memSize));
  }
  std::memset(tensor.sysMem[0].virAddr, 0, tensor.sysMem[0].memSize);
  std::memcpy(tensor.sysMem[0].virAddr, data.data(), data.size());
  Check(hbSysFlushMem(&tensor.sysMem[0], HB_SYS_MEM_CACHE_CLEAN), "hbSysFlushMem input");
}

void LoadTensorBytes(hbDNNTensor &tensor, const std::vector<uint8_t> &data) {
  if (data.size() > tensor.sysMem[0].memSize) {
    throw std::runtime_error("input has " + std::to_string(data.size()) +
                             " bytes, tensor memSize is " + std::to_string(tensor.sysMem[0].memSize));
  }
  std::memset(tensor.sysMem[0].virAddr, 0, tensor.sysMem[0].memSize);
  std::memcpy(tensor.sysMem[0].virAddr, data.data(), data.size());
  Check(hbSysFlushMem(&tensor.sysMem[0], HB_SYS_MEM_CACHE_CLEAN), "hbSysFlushMem input bytes");
}

bool ReadExact(std::istream &in, std::vector<uint8_t> &buffer) {
  in.read(reinterpret_cast<char *>(buffer.data()), static_cast<std::streamsize>(buffer.size()));
  return static_cast<size_t>(in.gcount()) == buffer.size();
}

std::vector<float> Softmax(const std::vector<float> &logits) {
  std::vector<float> probs(logits.size());
  const float top = *std::max_element(logits.begin(), logits.end());
  float sum = 0.0f;
  for (size_t i = 0; i < logits.size(); ++i) {
    probs[i] = std::exp(logits[i] - top);
    sum += probs[i];
  }
  for (float &value : probs) {
    value /= sum;
  }
  return probs;
}

std::vector<float> InferOnce(
    hbDNNHandle_t dnn,
    std::vector<hbDNNTensor> &inputs,
    std::vector<hbDNNTensor> &outputs,
    hbDNNInferCtrlParam &ctrl,
    double &elapsed_ms) {
  hbDNNTaskHandle_t task = nullptr;
  hbDNNTensor *output_ptr = outputs.data();
  const auto started = std::chrono::steady_clock::now();
  Check(hbDNNInfer(&task, &output_ptr, inputs.data(), dnn, &ctrl), "hbDNNInfer");
  Check(hbDNNWaitTaskDone(task, 10000), "hbDNNWaitTaskDone");
  const auto ended = std::chrono::steady_clock::now();
  Check(hbDNNReleaseTask(task), "hbDNNReleaseTask");
  Check(hbSysFlushMem(&outputs[0].sysMem[0], HB_SYS_MEM_CACHE_INVALIDATE), "hbSysFlushMem output");
  elapsed_ms = std::chrono::duration<double, std::milli>(ended - started).count();

  const size_t output_elements = ElementCount(outputs[0].properties.validShape);
  const float *ptr = static_cast<const float *>(outputs[0].sysMem[0].virAddr);
  return std::vector<float>(ptr, ptr + output_elements);
}

void PrintResultJson(double wall_ms, const std::vector<float> &logits) {
  const auto probs = Softmax(logits);
  const auto pred_it = std::max_element(probs.begin(), probs.end());
  const int pred = static_cast<int>(std::distance(probs.begin(), pred_it));
  std::cout << std::setprecision(9)
            << "RESULT {\"wall_ms\":" << wall_ms
            << ",\"pred\":" << pred
            << ",\"confidence\":" << probs[pred]
            << ",\"logits\":[";
  for (size_t i = 0; i < logits.size(); ++i) {
    if (i) std::cout << ",";
    std::cout << logits[i];
  }
  std::cout << "],\"probs\":[";
  for (size_t i = 0; i < probs.size(); ++i) {
    if (i) std::cout << ",";
    std::cout << probs[i];
  }
  std::cout << "]}" << std::endl;
}

Options ParseArgs(int argc, char **argv) {
  Options opts;
  for (int i = 1; i < argc; ++i) {
    std::string key = argv[i];
    auto need_value = [&](const std::string &name) -> std::string {
      if (i + 1 >= argc) {
        throw std::runtime_error("Missing value for " + name);
      }
      return argv[++i];
    };
    if (key == "--model-file") {
      opts.model_file = need_value(key);
    } else if (key == "--model-name") {
      opts.model_name = need_value(key);
    } else if (key == "--audio-bin") {
      opts.audio_bin = need_value(key);
    } else if (key == "--video-bin") {
      opts.video_bin = need_value(key);
    } else if (key == "--loops") {
      opts.loops = std::stoi(need_value(key));
    } else if (key == "--warmup") {
      opts.warmup = std::stoi(need_value(key));
    } else if (key == "--server") {
      opts.server = true;
    } else if (key == "--help" || key == "-h") {
      std::cout << "resident_hbdnn_infer --model-file MODEL.bin --model-name NAME "
                   "--audio-bin audio_f32.bin --video-bin video_f32.bin --loops 10 --warmup 1\n";
      std::exit(0);
    } else {
      throw std::runtime_error("Unknown argument: " + key);
    }
  }
  if (opts.loops <= 0) {
    throw std::runtime_error("--loops must be positive");
  }
  if (!opts.server && (opts.warmup < 0 || opts.warmup >= opts.loops)) {
    throw std::runtime_error("--warmup must be >= 0 and < --loops");
  }
  return opts;
}

}  // namespace

int main(int argc, char **argv) {
  try {
    const Options opts = ParseArgs(argc, argv);

    std::cout << "DNN version: " << hbDNNGetVersion() << "\n";
    hbPackedDNNHandle_t packed = nullptr;
    const char *model_files[] = {opts.model_file.c_str()};
    Check(hbDNNInitializeFromFiles(&packed, model_files, 1), "hbDNNInitializeFromFiles");

    hbDNNHandle_t dnn = nullptr;
    Check(hbDNNGetModelHandle(&dnn, packed, opts.model_name.c_str()), "hbDNNGetModelHandle");

    int32_t input_count = 0;
    int32_t output_count = 0;
    Check(hbDNNGetInputCount(&input_count, dnn), "hbDNNGetInputCount");
    Check(hbDNNGetOutputCount(&output_count, dnn), "hbDNNGetOutputCount");
    if (input_count != 2 || output_count != 1) {
      throw std::runtime_error("Expected 2 inputs and 1 output");
    }

    std::vector<hbDNNTensor> inputs(input_count);
    std::vector<hbDNNTensor> outputs(output_count);

    for (int i = 0; i < input_count; ++i) {
      const char *name = nullptr;
      hbDNNTensorProperties properties;
      Check(hbDNNGetInputName(&name, dnn, i), "hbDNNGetInputName");
      Check(hbDNNGetInputTensorProperties(&properties, dnn, i), "hbDNNGetInputTensorProperties");
      std::cout << "input " << i << " " << name << " valid=";
      PrintShape(properties.validShape);
      std::cout << " aligned=";
      PrintShape(properties.alignedShape);
      std::cout << " type=" << properties.tensorType
                << " layout=" << properties.tensorLayout
                << " bytes=" << properties.alignedByteSize << "\n";
      AllocateTensor(inputs[i], properties);
    }

    for (int i = 0; i < output_count; ++i) {
      const char *name = nullptr;
      hbDNNTensorProperties properties;
      Check(hbDNNGetOutputName(&name, dnn, i), "hbDNNGetOutputName");
      Check(hbDNNGetOutputTensorProperties(&properties, dnn, i), "hbDNNGetOutputTensorProperties");
      std::cout << "output " << i << " " << name << " valid=";
      PrintShape(properties.validShape);
      std::cout << " aligned=";
      PrintShape(properties.alignedShape);
      std::cout << " type=" << properties.tensorType
                << " layout=" << properties.tensorLayout
                << " bytes=" << properties.alignedByteSize << "\n";
      AllocateTensor(outputs[i], properties);
    }

    hbDNNInferCtrlParam ctrl;
    HB_DNN_INITIALIZE_INFER_CTRL_PARAM(&ctrl);

    if (opts.server) {
      const size_t audio_bytes = static_cast<size_t>(inputs[0].properties.validShape.dimensionSize[0]) *
                                 static_cast<size_t>(inputs[0].properties.validShape.dimensionSize[1]) *
                                 static_cast<size_t>(inputs[0].properties.validShape.dimensionSize[2]) *
                                 static_cast<size_t>(inputs[0].properties.validShape.dimensionSize[3]) *
                                 sizeof(float);
      const size_t video_bytes = static_cast<size_t>(inputs[1].properties.validShape.dimensionSize[0]) *
                                 static_cast<size_t>(inputs[1].properties.validShape.dimensionSize[1]) *
                                 static_cast<size_t>(inputs[1].properties.validShape.dimensionSize[2]) *
                                 static_cast<size_t>(inputs[1].properties.validShape.dimensionSize[3]) *
                                 static_cast<size_t>(inputs[1].properties.validShape.dimensionSize[4]) *
                                 sizeof(float);
      std::vector<uint8_t> audio_data(audio_bytes);
      std::vector<uint8_t> video_data(video_bytes);
      std::cerr << "READY audio_bytes=" << audio_bytes << " video_bytes=" << video_bytes << std::endl;
      while (true) {
        if (!ReadExact(std::cin, audio_data)) {
          break;
        }
        if (!ReadExact(std::cin, video_data)) {
          break;
        }
        LoadTensorBytes(inputs[0], audio_data);
        LoadTensorBytes(inputs[1], video_data);
        double elapsed_ms = 0.0;
        const auto logits = InferOnce(dnn, inputs, outputs, ctrl, elapsed_ms);
        PrintResultJson(elapsed_ms, logits);
      }
      for (auto &tensor : outputs) FreeTensor(tensor);
      for (auto &tensor : inputs) FreeTensor(tensor);
      Check(hbDNNRelease(packed), "hbDNNRelease");
      return 0;
    }

    LoadTensorFile(inputs[0], opts.audio_bin);
    LoadTensorFile(inputs[1], opts.video_bin);

    std::vector<double> timings_ms;
    std::vector<float> last_logits;
    for (int loop = 0; loop < opts.loops; ++loop) {
      double elapsed_ms = 0.0;
      last_logits = InferOnce(dnn, inputs, outputs, ctrl, elapsed_ms);
      if (loop >= opts.warmup) {
        timings_ms.push_back(elapsed_ms);
      }
      std::cout << "loop " << (loop + 1) << " wall_ms=" << elapsed_ms << " logits=[";
      for (size_t i = 0; i < last_logits.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << last_logits[i];
      }
      std::cout << "]\n";
    }

    const auto probs = Softmax(last_logits);
    const auto pred_it = std::max_element(probs.begin(), probs.end());
    const int pred = static_cast<int>(std::distance(probs.begin(), pred_it));
    const double avg_ms = std::accumulate(timings_ms.begin(), timings_ms.end(), 0.0) /
                          static_cast<double>(timings_ms.size());
    std::cout << "summary avg_ms=" << avg_ms << " pred=" << pred << " probs=[";
    for (size_t i = 0; i < probs.size(); ++i) {
      if (i) std::cout << ",";
      std::cout << probs[i];
    }
    std::cout << "]\n";

    for (auto &tensor : outputs) {
      FreeTensor(tensor);
    }
    for (auto &tensor : inputs) {
      FreeTensor(tensor);
    }
    Check(hbDNNRelease(packed), "hbDNNRelease");
    return 0;
  } catch (const std::exception &exc) {
    std::cerr << "ERROR: " << exc.what() << "\n";
    return 1;
  }
}


