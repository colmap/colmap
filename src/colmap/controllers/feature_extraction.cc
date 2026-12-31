// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/controllers/feature_extraction.h"

#include "colmap/feature/sift.h"
#include "colmap/scene/database.h"
#include "colmap/util/cuda.h"
#include "colmap/util/file.h"
#include "colmap/util/hash_containers.h"
#include "colmap/util/misc.h"
#include "colmap/util/opengl_utils.h"
#include "colmap/util/timer.h"

#include <algorithm>
#include <exception>
#include <numeric>

namespace colmap {
namespace {

void ScaleKeypoints(int bitmap_width,
                    int bitmap_height,
                    size_t camera_width,
                    size_t camera_height,
                    FeatureKeypoints* keypoints) {
  if (static_cast<size_t>(bitmap_width) != camera_width ||
      static_cast<size_t>(bitmap_height) != camera_height) {
    const float scale_x = static_cast<float>(camera_width) / bitmap_width;
    const float scale_y = static_cast<float>(camera_height) / bitmap_height;
    for (auto& keypoint : *keypoints) {
      keypoint.Rescale(scale_x, scale_y);
    }
  }
}

void MaskFeatures(const Bitmap& mask,
                  FeatureKeypoints* keypoints,
                  FeatureDescriptors* descriptors) {
  size_t out_index = 0;
  for (size_t i = 0; i < keypoints->size(); ++i) {
    const auto color = mask.GetPixel(static_cast<int>(keypoints->at(i).x),
                                     static_cast<int>(keypoints->at(i).y));
    if (!color || color->r == 0) {
      // Delete this keypoint by not copying it to the output.
    } else {
      // Retain this keypoint by copying it to the output index (in case this
      // index differs from its current position).
      if (out_index != i) {
        keypoints->at(out_index) = keypoints->at(i);
        for (int col = 0; col < descriptors->data.cols(); ++col) {
          descriptors->data(out_index, col) = descriptors->data(i, col);
        }
      }
      out_index += 1;
    }
  }

  keypoints->resize(out_index);
  descriptors->data.conservativeResize(out_index, descriptors->data.cols());
}

struct ImageData {
  ImageReader::Status status = ImageReader::Status::FAILURE;

  Rig rig;
  Camera camera;
  Image image;
  PosePrior pose_prior;
  std::unique_ptr<Bitmap> bitmap;
  std::unique_ptr<Bitmap> mask;

  FeatureKeypoints keypoints;
  FeatureDescriptors descriptors;
};

struct DecodeRequest {
  size_t index = 0;
  std::string image_name;
  ImageReader::DecodeMode mode = ImageReader::DecodeMode::kFull;
};

struct DecodeResult {
  size_t index = 0;
  ImageReader::DecodedImage decoded;
};

class ImageDecoderThread : public Thread {
 public:
  ImageDecoderThread(const ImageReaderOptions& reader_options,
                     int max_image_size,
                     JobQueue<DecodeRequest>* input_queue,
                     JobQueue<DecodeResult>* output_queue)
      : reader_options_(reader_options),
        max_image_size_(max_image_size),
        input_queue_(input_queue),
        output_queue_(output_queue) {}

 private:
  void Run() override {
    try {
      while (true) {
        auto input_job = input_queue_->Pop();
        if (!input_job.IsValid()) {
          break;
        }
        auto& req = input_job.Data();
        DecodeResult result;
        result.index = req.index;
        if (!IsStopped()) {
          result.decoded = ImageReader::DecodeImage(reader_options_,
                                                    req.image_name,
                                                    req.mode,
                                                    max_image_size_,
                                                    /*read_mask=*/true);
        }
        if (!output_queue_->Push(std::move(result))) {
          break;
        }
      }
    } catch (...) {
      input_queue_->Stop();
      output_queue_->Stop();
      throw;
    }
  }

  const ImageReaderOptions& reader_options_;
  const int max_image_size_;
  JobQueue<DecodeRequest>* input_queue_;
  JobQueue<DecodeResult>* output_queue_;
};

class FeatureExtractorThread : public Thread {
 public:
  FeatureExtractorThread(const FeatureExtractionOptions& extraction_options,
                         const std::shared_ptr<Bitmap>& camera_mask,
                         JobQueue<ImageData>* input_queue,
                         JobQueue<ImageData>* output_queue)
      : extraction_options_(extraction_options),
        camera_mask_(camera_mask),
        input_queue_(input_queue),
        output_queue_(output_queue) {
    THROW_CHECK(extraction_options_.Check());

    if (extraction_options_.RequiresOpenGL()) {
      opengl_context_ = std::make_unique<OpenGLContextManager>();
    }
  }

 private:
  void Run() override {
    if (opengl_context_ != nullptr) {
      THROW_CHECK(opengl_context_->MakeCurrent());
    }

    std::unique_ptr<FeatureExtractor> extractor =
        FeatureExtractor::Create(extraction_options_);
    if (extractor == nullptr) {
      LOG(ERROR) << "Failed to create feature extractor.";
      SignalInvalidSetup();
      return;
    }

    SignalValidSetup();

    try {
      while (true) {
        auto input_job = input_queue_->Pop();
        if (!input_job.IsValid()) {
          break;
        }
        if (IsStopped()) {
          continue;
        }

        auto& image_data = input_job.Data();

        if (image_data.status == ImageReader::Status::SUCCESS) {
          const int orig_width = image_data.bitmap->Width();
          const int orig_height = image_data.bitmap->Height();
          const int rot90 =
              image_data.pose_prior.HasGravity()
                  ? ComputeRot90FromGravity(image_data.pose_prior.gravity)
                  : 0;
          if (rot90 > 0) {
            image_data.bitmap->Rot90(rot90);
          }
          if (extractor->Extract(*image_data.bitmap,
                                 &image_data.keypoints,
                                 &image_data.descriptors)) {
            if (rot90 > 0) {
              const int w = image_data.bitmap->Width();
              const int h = image_data.bitmap->Height();
              for (auto& kp : image_data.keypoints) {
                kp.Rot90(4 - rot90, w, h);
              }
            }
            ScaleKeypoints(orig_width,
                           orig_height,
                           image_data.camera.width,
                           image_data.camera.height,
                           &image_data.keypoints);
            if (camera_mask_) {
              MaskFeatures(*camera_mask_,
                           &image_data.keypoints,
                           &image_data.descriptors);
            }
            if (image_data.mask) {
              MaskFeatures(*image_data.mask,
                           &image_data.keypoints,
                           &image_data.descriptors);
            }
          } else {
            image_data.status = ImageReader::Status::FAILURE;
          }
        }

        // Release the memory, since it is not used afterwards.
        // Warning: Do not reset the pointer, as we use it later
        // to check if a mask exists for logging purposes.
        *image_data.bitmap = Bitmap();
        if (image_data.mask) {
          *image_data.mask = Bitmap();
        }

        if (!output_queue_->Push(std::move(image_data))) {
          break;
        }
      }
    } catch (...) {
      input_queue_->Stop();
      output_queue_->Stop();
      throw;
    }
  }

  const FeatureExtractionOptions extraction_options_;
  std::shared_ptr<Bitmap> camera_mask_;

  std::unique_ptr<OpenGLContextManager> opengl_context_;

  JobQueue<ImageData>* input_queue_;
  JobQueue<ImageData>* output_queue_;
};

class FeatureWriterThread : public Thread {
 public:
  FeatureWriterThread(FeatureExtractorType extractor_type,
                      size_t num_images,
                      Database* database,
                      JobQueue<ImageData>* input_queue)
      : extractor_type_str_(FeatureExtractorTypeToString(extractor_type)),
        num_images_(num_images),
        database_(database),
        input_queue_(input_queue) {}

 private:
  void Run() override {
    size_t image_index = 0;
    try {
      while (true) {
        auto input_job = input_queue_->Pop();
        if (!input_job.IsValid()) {
          break;
        }
        if (IsStopped()) {
          continue;
        }

        auto& image_data = input_job.Data();

        image_index += 1;

        LOG(INFO) << StringPrintf(
            "Processed file [%d/%d]", image_index, num_images_);

        LOG(INFO) << StringPrintf("  Name:            %s",
                                  image_data.image.Name().c_str());

        if (image_data.status != ImageReader::Status::SUCCESS) {
          LOG(WARNING) << image_data.image.Name() << " "
                       << ImageReader::StatusToString(image_data.status);
          continue;
        }

        LOG(INFO) << StringPrintf("  Dimensions:      %d x %d",
                                  image_data.camera.width,
                                  image_data.camera.height);
        LOG(INFO) << StringPrintf("  Camera:          #%d - %s",
                                  image_data.camera.camera_id,
                                  image_data.camera.ModelName().c_str());
        if (image_data.camera.IsPerspective()) {
          LOG(INFO) << StringPrintf(
              "  Focal Length:    %.2fpx%s",
              image_data.camera.MeanFocalLength(),
              image_data.camera.HasPriorFocalLength() ? " (Prior)" : "");
        }
        LOG(INFO) << "  Features:        " << image_data.keypoints.size()
                  << " (" << extractor_type_str_ << ")";
        if (image_data.mask) {
          LOG(INFO) << "  Mask:            Yes";
        }

        DatabaseTransaction database_transaction(database_);

        if (image_data.image.ImageId() == kInvalidImageId) {
          image_data.image.SetImageId(database_->WriteImage(image_data.image));

          if (image_data.pose_prior.HasPosition() ||
              image_data.pose_prior.HasGravity()) {
            if (image_data.pose_prior.HasPosition()) {
              LOG(INFO) << StringPrintf(
                  "  GPS:             LAT=%.3f, LON=%.3f, ALT=%.3f",
                  image_data.pose_prior.position.x(),
                  image_data.pose_prior.position.y(),
                  image_data.pose_prior.position.z());
            }
            if (image_data.pose_prior.HasGravity()) {
              LOG(INFO) << StringPrintf(
                  "  Gravity:         X=%.3f, Y=%.3f, Z=%.3f",
                  image_data.pose_prior.gravity.x(),
                  image_data.pose_prior.gravity.y(),
                  image_data.pose_prior.gravity.z());
            }
            image_data.pose_prior.corr_data_id = image_data.image.DataId();
            image_data.pose_prior.pose_prior_id =
                database_->WritePosePrior(image_data.pose_prior);
          }

          Frame frame;
          frame.SetRigId(image_data.rig.RigId());
          frame.AddDataId(image_data.image.DataId());
          database_->WriteFrame(frame);
        }

        if (!database_->ExistsKeypoints(image_data.image.ImageId())) {
          database_->WriteKeypoints(image_data.image.ImageId(),
                                    image_data.keypoints);
        }

        if (!database_->ExistsDescriptors(image_data.image.ImageId())) {
          database_->WriteDescriptors(image_data.image.ImageId(),
                                      image_data.descriptors);
        }
      }
    } catch (...) {
      input_queue_->Stop();
      throw;
    }
  }

  const std::string extractor_type_str_;
  const size_t num_images_;
  Database* database_;
  JobQueue<ImageData>* input_queue_;
};

ImageReaderOptions DeduplicateImageNames(ImageReaderOptions options) {
  if (options.image_names.size() > 1) {
    std::sort(options.image_names.begin(), options.image_names.end());
    options.image_names.erase(
        std::unique(options.image_names.begin(), options.image_names.end()),
        options.image_names.end());
  }
  return options;
}

// Feature extraction class to extract features for all images in a directory.
class FeatureExtractorController : public Thread {
 public:
  FeatureExtractorController(const std::filesystem::path& database_path,
                             const ImageReaderOptions& reader_options,
                             const FeatureExtractionOptions& extraction_options)
      : reader_options_(DeduplicateImageNames(reader_options)),
        extraction_options_(extraction_options),
        database_(Database::Open(database_path)),
        image_reader_(reader_options_, database_.get()) {
    THROW_CHECK(reader_options_.Check());
    THROW_CHECK(extraction_options_.Check());

    std::shared_ptr<Bitmap> camera_mask;
    if (!reader_options_.camera_mask_path.empty()) {
      if (ExistsFile(reader_options_.camera_mask_path)) {
        camera_mask = std::make_shared<Bitmap>();
        if (!camera_mask->Read(reader_options_.camera_mask_path,
                               /*as_rgb=*/false)) {
          LOG(ERROR) << "Failed to read invalid mask file at: "
                     << reader_options_.camera_mask_path
                     << ". No mask is going to be used.";
          camera_mask.reset();
        }
      } else {
        LOG(ERROR) << "Mask at " << reader_options_.camera_mask_path
                   << " does not exist.";
      }
    }

    num_threads_ = GetEffectiveNumThreads(extraction_options_.num_threads);
    THROW_CHECK_GT(num_threads_, 0);

    // Determine if GPU extraction should be used. SIFT GPU extraction is not
    // supported with domain_size_pooling or estimate_affine_shape, which
    // require CPU-based covariant SIFT.
    auto worker_extraction_options = extraction_options_;
    if (extraction_options_.type == FeatureExtractorType::SIFT &&
        (extraction_options_.sift->domain_size_pooling ||
         extraction_options_.sift->estimate_affine_shape)) {
      worker_extraction_options.use_gpu = false;
    }

    int num_extractors = 0;
    std::vector<int> gpu_indices;
    if (worker_extraction_options.use_gpu) {
      gpu_indices = CSVToVector<int>(extraction_options_.gpu_index);
      THROW_CHECK_GT(gpu_indices.size(), 0);

#if defined(COLMAP_CUDA_ENABLED) || defined(COLMAP_HIP_ENABLED)
      if (gpu_indices.size() == 1 && gpu_indices[0] == -1) {
        const int num_gpu_devices = GetNumCudaDevices();
        THROW_CHECK_GT(num_gpu_devices, 0);
        gpu_indices.resize(num_gpu_devices);
        std::iota(gpu_indices.begin(), gpu_indices.end(), 0);
      }
#endif  // COLMAP_CUDA_ENABLED || COLMAP_HIP_ENABLED

      num_extractors = static_cast<int>(gpu_indices.size());
    } else {
      const static FeatureExtractionOptions kDefaultExtractionOptions;
      if (extraction_options_.num_threads == -1 &&
          extraction_options_.type == FeatureExtractorType::SIFT &&
          extraction_options_.max_image_size ==
              kDefaultExtractionOptions.max_image_size &&
          extraction_options_.sift->first_octave ==
              kDefaultExtractionOptions.sift->first_octave) {
        LOG(WARNING)
            << "Your current options use the maximum number of "
               "threads on the machine to extract features. Extracting SIFT "
               "features on the CPU can consume a lot of RAM per thread for "
               "large images. Consider reducing the maximum image size and/or "
               "the first octave or manually limit the number of extraction "
               "threads. Ignore this warning, if your machine has sufficient "
               "memory for the current settings.";
      }

      switch (extraction_options_.type) {
        case FeatureExtractorType::SIFT:
          // Prevent nested threading, as we multi-thread at the controller
          // level as SIFT extraction doesn't require much RAM per extractor.
          num_extractors = num_threads_;
          worker_extraction_options.num_threads = 1;
          break;
        case FeatureExtractorType::ALIKED_N16ROT:
        case FeatureExtractorType::ALIKED_N32:
        case FeatureExtractorType::LOMA_B:
        case FeatureExtractorType::LOMA_B128:
          // Use a single extractor with parallelization per image because
          // ALIKED/LoMa require a lot of RAM per extractor (LoMa's DeDoDe-G
          // descriptor graph alone is ~1.3GB) and would otherwise OOM with
          // one extractor instance per CPU thread.
          num_extractors = 1;
          worker_extraction_options.num_threads = num_threads_;
          break;
        default:
          LOG(FATAL_THROW) << "Unknown feature extractor type: "
                           << FeatureExtractorTypeToString(
                                  extraction_options_.type);
      }
    }

    THROW_CHECK_GT(num_extractors, 0);

    // Bound queue capacity to keep memory usage modest (especially when
    // full-resolution per-image masks are loaded) while avoiding single-slot
    // stalls between decoding, extraction, and writing.
    const bool has_per_image_masks = !reader_options_.mask_path.empty();
    const size_t max_queue_size = has_per_image_masks ? 4 : 8;
    const size_t queue_size =
        std::min<size_t>(std::max<size_t>(2, num_extractors), max_queue_size);
    extractor_queue_ = std::make_unique<JobQueue<ImageData>>(queue_size);
    writer_queue_ = std::make_unique<JobQueue<ImageData>>(queue_size);

    if (worker_extraction_options.use_gpu) {
      // Prevent nested threading, as we multi-thread at the controller level.
      worker_extraction_options.num_threads =
          std::max(num_threads_ / static_cast<int>(gpu_indices.size()), 1);

      for (const int gpu_index : gpu_indices) {
        worker_extraction_options.gpu_index = std::to_string(gpu_index);
        extractors_.emplace_back(
            std::make_unique<FeatureExtractorThread>(worker_extraction_options,
                                                     camera_mask,
                                                     extractor_queue_.get(),
                                                     writer_queue_.get()));
      }
    } else {
      for (int i = 0; i < num_extractors; ++i) {
        extractors_.emplace_back(
            std::make_unique<FeatureExtractorThread>(worker_extraction_options,
                                                     camera_mask,
                                                     extractor_queue_.get(),
                                                     writer_queue_.get()));
      }
    }

    writer_ = std::make_unique<FeatureWriterThread>(extraction_options_.type,
                                                    image_reader_.NumImages(),
                                                    database_.get(),
                                                    writer_queue_.get());
  }

 private:
  void Run() override {
    LOG_HEADING1("Feature extraction");
    Timer run_timer;
    run_timer.Start();

    std::exception_ptr first_exception;
    auto capture_wait = [&](Thread* thread) {
      if (thread == nullptr) {
        return;
      }
      try {
        thread->Wait();
      } catch (...) {
        if (!first_exception) {
          first_exception = std::current_exception();
        }
      }
    };

    const size_t num_images = image_reader_.NumImages();
    const bool has_per_image_masks = !reader_options_.mask_path.empty();
    const size_t max_in_flight = std::min<size_t>(
        static_cast<size_t>(num_threads_) * 2, has_per_image_masks ? 8 : 16);
    std::unique_ptr<JobQueue<DecodeRequest>> decode_queue;
    std::unique_ptr<JobQueue<DecodeResult>> decoded_queue;
    std::vector<std::unique_ptr<Thread>> decoders;
    bool decoders_started = false;
    bool extractors_started = false;
    bool writer_started = false;

    auto shutdown = [&](bool drain) {
      if (decoders_started) {
        if (drain) {
          decode_queue->Wait();
        } else {
          decode_queue->Clear();
          decoded_queue->Clear();
        }
        decode_queue->Stop();
        decoded_queue->Stop();
        for (auto& decoder : decoders) {
          capture_wait(decoder.get());
        }
        decoders_started = false;
      }
      if (extractors_started) {
        if (drain) {
          extractor_queue_->Wait();
        } else {
          extractor_queue_->Clear();
        }
        extractor_queue_->Stop();
        for (auto& extractor : extractors_) {
          capture_wait(extractor.get());
        }
        extractors_started = false;
      }
      if (writer_started) {
        if (drain) {
          writer_queue_->Wait();
        } else {
          writer_queue_->Clear();
        }
        writer_queue_->Stop();
        capture_wait(writer_.get());
        writer_started = false;
      }
    };

    try {
      for (auto& extractor : extractors_) {
        extractor->Start();
      }
      extractors_started = true;

      writer_->Start();
      writer_started = true;

      bool valid_setup = true;
      for (auto& extractor : extractors_) {
        if (!extractor->CheckValidSetup()) {
          valid_setup = false;
        }
      }
      if (!valid_setup) {
        shutdown(/*drain=*/false);
        if (first_exception) {
          std::rethrow_exception(first_exception);
        }
        return;
      }

      if (num_images > 0) {
        const int max_image_size = extraction_options_.EffMaxImageSize();
        const int num_decoder_threads =
            std::min<int>(num_threads_, static_cast<int>(num_images));
        decode_queue = std::make_unique<JobQueue<DecodeRequest>>(max_in_flight);
        decoded_queue = std::make_unique<JobQueue<DecodeResult>>(max_in_flight);
        for (int i = 0; i < num_decoder_threads; ++i) {
          decoders.emplace_back(
              std::make_unique<ImageDecoderThread>(image_reader_.Options(),
                                                   max_image_size,
                                                   decode_queue.get(),
                                                   decoded_queue.get()));
          decoders.back()->Start();
        }
        decoders_started = true;

        const std::vector<std::string>& image_names =
            image_reader_.ImageNames();
        FlatHashMap<size_t, ImageReader::DecodedImage> reordered;
        size_t next_submit = 0;
        size_t next_consume = 0;
        size_t in_flight = 0;
        bool aborted = false;

        // Decode and resize images in parallel across bounded worker queues
        // while consuming results in strict ImageNames() order so ImageReader
        // camera/rig grouping stays deterministic.
        while (next_consume < num_images) {
          if (IsStopped()) {
            aborted = true;
            break;
          }

          while (next_submit < num_images && in_flight < max_in_flight) {
            const std::string& image_name = image_names[next_submit];
            const ImageReader::DecodeMode mode =
                image_reader_.PlanDecode(image_name);
            if (mode == ImageReader::DecodeMode::kSkip) {
              ImageReader::DecodedImage skipped;
              skipped.image_name = image_name;
              skipped.mode = ImageReader::DecodeMode::kSkip;
              skipped.max_image_size = max_image_size;
              reordered.emplace(next_submit, std::move(skipped));
            } else {
              DecodeRequest req{next_submit, image_name, mode};
              if (!decode_queue->Push(std::move(req))) {
                aborted = true;
                break;
              }
            }
            ++next_submit;
            ++in_flight;
          }

          if (aborted) {
            break;
          }

          while (reordered.find(next_consume) == reordered.end()) {
            auto result_job = decoded_queue->Pop();
            if (!result_job.IsValid()) {
              aborted = true;
              break;
            }
            auto& res = result_job.Data();
            reordered.emplace(res.index, std::move(res.decoded));
          }

          if (aborted || IsStopped()) {
            aborted = true;
            break;
          }

          auto it = reordered.find(next_consume);
          ImageReader::DecodedImage decoded = std::move(it->second);
          reordered.erase(it);
          --in_flight;
          ++next_consume;

          ImageData image_data;
          image_data.bitmap = std::make_unique<Bitmap>();
          Bitmap mask;
          image_data.status =
              image_reader_.NextFromDecoded(std::move(decoded),
                                            &image_data.rig,
                                            &image_data.camera,
                                            &image_data.image,
                                            &image_data.pose_prior,
                                            image_data.bitmap.get(),
                                            &mask);
          if (!mask.IsEmpty()) {
            image_data.mask = std::make_unique<Bitmap>(std::move(mask));
          }

          if (!extractor_queue_->Push(std::move(image_data))) {
            aborted = true;
            break;
          }
        }

        shutdown(/*drain=*/!aborted && !IsStopped());
      } else {
        shutdown(/*drain=*/!IsStopped());
      }
    } catch (...) {
      first_exception = std::current_exception();
      shutdown(/*drain=*/false);
    }

    if (first_exception) {
      std::rethrow_exception(first_exception);
    }

    run_timer.PrintMinutes();
  }

  const ImageReaderOptions reader_options_;
  const FeatureExtractionOptions extraction_options_;
  int num_threads_ = 1;

  std::shared_ptr<Database> database_;
  ImageReader image_reader_;

  std::unique_ptr<JobQueue<ImageData>> extractor_queue_;
  std::unique_ptr<JobQueue<ImageData>> writer_queue_;

  std::vector<std::unique_ptr<Thread>> extractors_;
  std::unique_ptr<Thread> writer_;
};

// Import features from text files. Each image must have a corresponding text
// file with the same name and an additional ".txt" suffix.
// Currently hard-coded to support SIFT features.
class FeatureImporterController : public Thread {
 public:
  FeatureImporterController(const std::filesystem::path& database_path,
                            const ImageReaderOptions& reader_options,
                            const std::filesystem::path& import_path)
      : database_path_(database_path),
        reader_options_(reader_options),
        import_path_(import_path) {}

 private:
  void Run() override {
    LOG_HEADING1("Feature import");
    Timer run_timer;
    run_timer.Start();

    if (!ExistsDir(import_path_)) {
      LOG(ERROR) << "Import directory does not exist.";
      return;
    }

    auto database = Database::Open(database_path_);
    ImageReader image_reader(reader_options_, database.get());

    while (image_reader.NextIndex() < image_reader.NumImages()) {
      if (IsStopped()) {
        break;
      }

      LOG(INFO) << StringPrintf("Processing file [%d/%d]",
                                image_reader.NextIndex() + 1,
                                image_reader.NumImages());

      // Load image data and possibly save camera to database.
      Rig rig;
      Camera camera;
      Image image;
      PosePrior pose_prior;
      Bitmap bitmap;
      if (image_reader.Next(
              &rig, &camera, &image, &pose_prior, &bitmap, nullptr) !=
          ImageReader::Status::SUCCESS) {
        continue;
      }

      const auto path = import_path_ / (image.Name() + ".txt");

      if (ExistsFile(path)) {
        FeatureKeypoints keypoints;
        FeatureDescriptors descriptors;
        LoadSiftFeaturesFromTextFile(path, &keypoints, &descriptors);

        LOG(INFO) << "Features:       " << keypoints.size()
                  << "(Imported SIFT)";

        DatabaseTransaction database_transaction(database.get());

        if (image.ImageId() == kInvalidImageId) {
          image.SetImageId(database->WriteImage(image));

          if (pose_prior.HasPosition() || pose_prior.HasGravity()) {
            pose_prior.corr_data_id = image.DataId();
            pose_prior.pose_prior_id = database->WritePosePrior(pose_prior);
          }

          Frame frame;
          frame.SetRigId(rig.RigId());
          frame.AddDataId(image.DataId());
          database->WriteFrame(frame);
        }

        if (!database->ExistsKeypoints(image.ImageId())) {
          database->WriteKeypoints(image.ImageId(), keypoints);
        }

        if (!database->ExistsDescriptors(image.ImageId())) {
          database->WriteDescriptors(image.ImageId(), descriptors);
        }
      } else {
        LOG(INFO) << "SKIP: No features found at " << path;
      }
    }

    run_timer.PrintMinutes();
  }

  const std::filesystem::path database_path_;
  const ImageReaderOptions reader_options_;
  const std::filesystem::path import_path_;
};

}  // namespace

std::unique_ptr<Thread> CreateFeatureExtractorController(
    const std::filesystem::path& database_path,
    const ImageReaderOptions& reader_options,
    const FeatureExtractionOptions& extraction_options) {
  return std::make_unique<FeatureExtractorController>(
      database_path, reader_options, extraction_options);
}

std::unique_ptr<Thread> CreateFeatureImporterController(
    const std::filesystem::path& database_path,
    const ImageReaderOptions& reader_options,
    const std::filesystem::path& import_path) {
  return std::make_unique<FeatureImporterController>(
      database_path, reader_options, import_path);
}

}  // namespace colmap
