import type { ComponentType } from "react";
import DigitsDemo from "./digits/DigitsDemo";
import MlpDemo from "./mlp/MlpDemo";
import PerceptronDemo from "./perceptron/PerceptronDemo";

/**
 * Demo pages by the "demo" key in curriculum.json.
 * A new lesson adds its demo here (built from the components in src/viz)
 * and a matching trace builder in webapp/backend/app/demos/.
 */
export const DEMOS: Record<string, ComponentType<{ moduleId: string }>> = {
  perceptron: PerceptronDemo,
  mlp: MlpDemo,
  digits: DigitsDemo,
};
