// How modules and practical examples link to each other (curriculum.json "builtOn").

import type { Curriculum, Module, Practical } from "../api";
import type { ModuleRef } from "./links";

export type ItemKind = "module" | "practical";

/** Route prefix of an item's pages. */
export function itemBase(kind: ItemKind, id: string): string {
  return kind === "practical" ? `/practical/${id}` : `/m/${id}`;
}

/** Practical ids are stored lower case ("p1") and shown upper case ("P1"). */
export const displayId = (id: string) => id.toUpperCase();

/** Every module and practical example, for resolving links between their docs. */
export function linkTargets(curriculum: Curriculum | null): ModuleRef[] {
  if (!curriculum) return [];
  return [
    ...curriculum.modules,
    ...(curriculum.practicals ?? []).map((p) => ({ id: p.id, folder: p.folder, base: itemBase("practical", p.id) })),
  ];
}

/** The modules a practical example builds on, in curriculum order of its list. */
export function builtOnModules(curriculum: Curriculum | null, practical: Practical): (Module & { why: string })[] {
  if (!curriculum) return [];
  return practical.builtOn.flatMap(({ id, why }) => {
    const module = curriculum.modules.find((m) => m.id === id);
    return module ? [{ ...module, why }] : [];
  });
}

/** The practical examples that use a module. */
export function practicalsUsing(curriculum: Curriculum | null, moduleId: string): Practical[] {
  return (curriculum?.practicals ?? []).filter((p) => p.builtOn.some((b) => b.id === moduleId));
}
