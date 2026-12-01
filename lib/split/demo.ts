import { apportion } from "@/lib/split/apportion";
import { applyCashRounding } from "@/lib/split/cashRound";
import { computeSplit } from "@/lib/split/engine";
import { parseInstruction } from "@/lib/split/fallback-parser";
import { aggregateBalances, defaultSettlement, type BillForBalances, type PersonBalance } from "@/lib/split/settle";
import { parseShareInstruction } from "@/lib/split/shares-parser";
import { computeShareSplit } from "@/lib/split/shares";
import type { Cents, Receipt, SplitResult } from "@/types/domain";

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

// ---- the feature tiles ----------------------------------------------------------------------

/** The demo's "today", so dates and due-in-days never depend on when the page is opened. */
export const DEMO_DATE = "2026-10-20";

/** Bills for the "Exact to the cent" tile: amounts that don't divide evenly. */
export const EXACT_CASES: { label: string; total: Cents; people: number }[] = [
  { label: "RM100 ÷ 3", total: 10000, people: 3 },
  { label: "RM37 ÷ 2", total: 3700, people: 2 },
  { label: "RM70.64 ÷ 3", total: 7064, people: 3 },
];

/** An equal split with the leftover cents placed fairly (lib/split/apportion.ts): always adds up. */
export const exactShares = (total: Cents, people: number): Cents[] => apportion(total, Array(people).fill(1));

/** The equal split of the demo receipt, rounded for cash: everyone but the biggest share rounds, one absorbs. */
export function cashShares(unit: number) {
  const exact = exactShares(DEMO_RECEIPT.total, DEMO_PEOPLE.length);
  return { exact, ...applyCashRounding(exact, unit) };
}

/** Two bills Alex paid for, so the balance tile shows a real cross-bill total from aggregateBalances(). */
export function demoBalances(): PersonBalance[] {
  const bill = (id: string, title: string, createdAt: string, split: { name: string; amount: Cents }[]): BillForBalances => ({
    id,
    title,
    createdAt,
    currency: DEMO_RECEIPT.currency,
    split,
    settlement: { ...defaultSettlement(split, "Alex"), dueDate: "2026-10-23" },
  });
  const dinner = runDemoSplit("Riley pays for the drinks, split the rest equally");
  const dinnerSplit = dinner.kind === "ask" ? [] : dinner.result.splits.map(({ name, amount }) => ({ name, amount }));
  const movies = exactShares(5400, 2).map((amount, i) => ({ name: ["Alex", "Riley"][i], amount }));
  return aggregateBalances(
    [bill("demo-movies", "Movie night", "2026-10-12", movies), bill("demo-dinner", DEMO_TITLE, DEMO_DATE, dinnerSplit)],
    DEMO_DATE,
  );
}
