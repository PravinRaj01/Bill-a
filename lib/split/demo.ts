import { computeSplit } from "@/lib/split/engine";
import { parseInstruction } from "@/lib/split/fallback-parser";
import { parseShareInstruction } from "@/lib/split/shares-parser";
import { computeShareSplit } from "@/lib/split/shares";
import type { Receipt, SplitResult } from "@/types/domain";

// The landing page's live demo: a sample receipt split by a plain-words instruction, entirely on the
// device. It is the no-AI path of lib/ai/planSplit.ts (whole-bill shares first, then the on-device rules
// parser), so what a visitor sees is what the app does without a key. Every amount comes from the engine.

export const DEMO_PEOPLE = ["Alex", "Riley", "Sam"];
export const DEMO_TITLE = "Hawker dinner";

const item = (name: string, quantity: number, unitPrice: number) => ({ name, quantity, unitPrice, totalPrice: quantity * unitPrice });

// Subtotal RM60.90, 10% service (RM6.09) and 6% SST (RM3.65): RM70.64.
export const DEMO_RECEIPT: Receipt = {
  items: [
    item("Nasi Lemak Ayam", 1, 1290),
    item("Char Kway Teow", 1, 1150),
    item("Mee Goreng Mamak", 1, 1090),
    item("Satay (10 sticks)", 1, 1500),
    item("Teh Tarik", 2, 320),
    item("Milo Ais", 1, 420),
  ],
  tax: 974,
  total: 7064,
  currency: "RM",
};

export const DEMO_PRESETS = [
  "Split everything equally",
  "Riley pays for the drinks, split the rest equally",
  "Alex had the nasi lemak, Sam had the char kway teow, share the rest",
  "Alex 50%, the rest equally",
];

export type DemoOutcome =
  | { kind: "split"; result: SplitResult; how: string }
  | { kind: "unsure"; result: SplitResult; how: string }
  | { kind: "ask"; message: string };

export function runDemoSplit(instruction: string, receipt: Receipt = DEMO_RECEIPT, people: string[] = DEMO_PEOPLE): DemoOutcome {
  const text = instruction.trim() || "Split everything equally";

  const shares = parseShareInstruction(text, people, receipt.total, receipt.items);
  if (shares.kind === "ask") {
    const chip = shares.chips[0];
    return { kind: "ask", message: chip && "message" in chip ? chip.message : "Those shares don't add up. Try again." };
  }
  if (shares.kind === "shares") {
    return { kind: "split", result: computeShareSplit(people, shares.amounts, shares.labels, receipt.total, shares.notes), how: "Split by the shares you gave, on your device" };
  }

  const rules = parseInstruction(text, people, receipt.items);
  const result = computeSplit(receipt, people, rules.plan, true);
  if (rules.chips.length > 0 || !rules.understood) {
    return { kind: "unsure", result, how: "Not sure about part of that, so what wasn't clear is split equally" };
  }
  return { kind: "split", result, how: "Split by item on your device, tax shared in proportion" };
}
