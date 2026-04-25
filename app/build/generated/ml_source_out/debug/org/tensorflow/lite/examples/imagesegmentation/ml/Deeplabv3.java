package org.tensorflow.lite.examples.imagesegmentation.ml;

import android.content.Context;
import androidx.annotation.NonNull;
import java.io.IOException;
import java.lang.Integer;
import java.lang.Object;
import java.lang.String;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.tensorflow.lite.DataType;
import org.tensorflow.lite.support.common.FileUtil;
import org.tensorflow.lite.support.common.TensorProcessor;
import org.tensorflow.lite.support.common.ops.CastOp;
import org.tensorflow.lite.support.common.ops.DequantizeOp;
import org.tensorflow.lite.support.common.ops.NormalizeOp;
import org.tensorflow.lite.support.common.ops.QuantizeOp;
import org.tensorflow.lite.support.image.ImageProcessor;
import org.tensorflow.lite.support.image.TensorImage;
import org.tensorflow.lite.support.image.ops.ResizeOp;
import org.tensorflow.lite.support.image.ops.ResizeOp.ResizeMethod;
import org.tensorflow.lite.support.label.Category;
import org.tensorflow.lite.support.label.TensorLabel;
import org.tensorflow.lite.support.metadata.MetadataExtractor;
import org.tensorflow.lite.support.model.Model;
import org.tensorflow.lite.support.tensorbuffer.TensorBuffer;

/**
 * Semantic image segmentation predicts whether each pixel of an image is associated with a certain class.
 */
public final class Deeplabv3 {
  @NonNull
  private final ImageProcessor imageProcessor;

  private int imageHeight;

  private int imageWidth;

  @NonNull
  private final List<String> labelmap;

  @NonNull
  private final TensorProcessor segmentationMasksPostProcessor;

  @NonNull
  private final Model model;

  private Deeplabv3(@NonNull Context context, @NonNull Model.Options options) throws IOException {
    model = Model.createModel(context, "deeplabv3.tflite", options);
    MetadataExtractor extractor = new MetadataExtractor(model.getData());
    ImageProcessor.Builder imageProcessorBuilder = new ImageProcessor.Builder()
      .add(new ResizeOp(257, 257, ResizeMethod.NEAREST_NEIGHBOR))
      .add(new NormalizeOp(new float[] {127.5f}, new float[] {127.5f}))
      .add(new QuantizeOp(0f, 0.0f))
      .add(new CastOp(DataType.FLOAT32));
    imageProcessor = imageProcessorBuilder.build();
    TensorProcessor.Builder segmentationMasksPostProcessorBuilder = new TensorProcessor.Builder()
      .add(new DequantizeOp((float)0, (float)0.0))
      .add(new NormalizeOp(new float[] {0.0f}, new float[] {1.0f}));
    segmentationMasksPostProcessor = segmentationMasksPostProcessorBuilder.build();
    labelmap = FileUtil.loadLabels(extractor.getAssociatedFile("labelmap.txt"));
  }

  @NonNull
  public static Deeplabv3 newInstance(@NonNull Context context) throws IOException {
    return new Deeplabv3(context, (new Model.Options.Builder()).build());
  }

  @NonNull
  public static Deeplabv3 newInstance(@NonNull Context context, @NonNull Model.Options options)
      throws IOException {
    return new Deeplabv3(context, options);
  }

  @NonNull
  public Outputs process(@NonNull TensorImage image) {
    imageHeight = image.getHeight();
    imageWidth = image.getWidth();
    TensorImage processedimage = imageProcessor.process(image);
    Outputs outputs = new Outputs(model);
    model.run(new Object[] {processedimage.getBuffer()}, outputs.getBuffer());
    return outputs;
  }

  public void close() {
    model.close();
  }

  @NonNull
  public Outputs process(@NonNull TensorBuffer image) {
    TensorBuffer processedimage = image;
    Outputs outputs = new Outputs(model);
    model.run(new Object[] {processedimage.getBuffer()}, outputs.getBuffer());
    return outputs;
  }

  public class Outputs {
    private TensorBuffer segmentationMasks;

    private Outputs(Model model) {
      this.segmentationMasks = TensorBuffer.createFixedSize(model.getOutputTensorShape(0), DataType.FLOAT32);
    }

    @NonNull
    public List<Category> getSegmentationMasksAsCategoryList() {
      return new TensorLabel(labelmap, segmentationMasksPostProcessor.process(segmentationMasks)).getCategoryList();
    }

    @NonNull
    public TensorBuffer getSegmentationMasksAsTensorBuffer() {
      return segmentationMasksPostProcessor.process(segmentationMasks);
    }

    @NonNull
    private Map<Integer, Object> getBuffer() {
      Map<Integer, Object> outputs = new HashMap<>();
      outputs.put(0, segmentationMasks.getBuffer());
      return outputs;
    }
  }
}
