import type { ComponentType } from "react";
import CnnDemo from "./cnn/CnnDemo";
import DigitsDemo from "./digits/DigitsDemo";
import EmbeddingsDemo from "./embeddings/EmbeddingsDemo";
import MlpDemo from "./mlp/MlpDemo";
import PerceptronDemo from "./perceptron/PerceptronDemo";
import RnnDemo from "./rnn/RnnDemo";
import SoftmaxDemo from "./softmax/SoftmaxDemo";
import TransformerDemo from "./transformer/TransformerDemo";

/**
 * Demo pages by the "demo" key in curriculum.json.
 * A new lesson adds its demo here (built from the components in src/viz)
 * and a matching trace builder in webapp/backend/app/demos/.
 */
export const DEMOS: Record<string, ComponentType<{ moduleId: string }>> = {
  perceptron: PerceptronDemo,
  mlp: MlpDemo,
  softmax: SoftmaxDemo,
  digits: DigitsDemo,
  cnn: CnnDemo,
  rnn: RnnDemo,
  embeddings: EmbeddingsDemo,
  transformer: TransformerDemo,
};
