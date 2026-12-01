import { describe, expect, it } from "vitest";
import { DEMO_PRESETS, DEMO_RECEIPT, EXACT_CASES, cashShares, demoBalances, exactShares, runDemoSplit } from "./demo";
import { defaultSettlement, settleView } from "./settle";

const amounts = (text: string) => {
  const o = runDemoSplit(text);
  if (o.kind === "ask") throw new Error(o.message);
  return Object.fromEntries(o.result.splits.map((s) => [s.name, s.amount]));
};
const sum = (r: Record<string, number>) => Object.values(r).reduce((a, b) => a + b, 0);

describe("landing demo", () => {
  it("the sample receipt adds up", () => {
    const subtotal = DEMO_RECEIPT.items.reduce((a, it) => a + it.totalPrice, 0);
    expect(subtotal + DEMO_RECEIPT.tax).toBe(DEMO_RECEIPT.total);
  });

  it.each(DEMO_PRESETS)("preset %s is understood and adds up to the total", (text) => {
    const o = runDemoSplit(text);
    expect(o.kind).toBe("split");
    expect(sum(amounts(text))).toBe(DEMO_RECEIPT.total);
  });

  it("splits equally down to the cent", () => {
    expect(amounts("Split everything equally")).toEqual({ Alex: 2355, Riley: 2355, Sam: 2354 });
  });

  it("gives the drinks to Riley and shares the rest", () => {
    const r = amounts("Riley pays for the drinks, split the rest equally");
    expect(r.Alex).toBe(r.Sam);
    expect(r.Riley).toBeGreaterThan(r.Alex);
  });

  it("reads whole-bill shares", () => {
    expect(amounts("Alex 50%, the rest equally")).toEqual({ Alex: 3532, Riley: 1766, Sam: 1766 });
  });

  it("asks instead of guessing when shares don't add up", () => {
    expect(runDemoSplit("Alex 70%, Riley 50%").kind).toBe("ask");
  });

  it("falls back to an equal split it flags as unsure", () => {
    const o = runDemoSplit("asdf");
    expect(o.kind).toBe("unsure");
  });

  it("settles with the fewest transfers to whoever paid", () => {
    const o = runDemoSplit("Split everything equally");
    if (o.kind === "ask") throw new Error("unexpected");
    const view = settleView(o.result.splits, defaultSettlement(o.result.splits, "Alex"), "2026-10-20");
    expect(view && view.ok && view.transfers.map((t) => `${t.from}->${t.to}:${t.amount}`)).toEqual(["Riley->Alex:2355", "Sam->Alex:2354"]);
  });


  it.each(EXACT_CASES)("exact tile: $label adds up", ({ total, people }) => {
    const shares = exactShares(total, people);
    expect(shares.reduce((a, b) => a + b, 0)).toBe(total);
    expect(Math.max(...shares) - Math.min(...shares)).toBeLessThanOrEqual(1);
  });

  it("exact tile: RM100 between three is 33.34 / 33.33 / 33.33", () => {
    expect(exactShares(10000, 3).sort((a, b) => b - a)).toEqual([3334, 3333, 3333]);
  });

  it.each([1, 5, 100])("rounding tile: unit %i keeps the total", (unit) => {
    const r = cashShares(unit);
    expect(r.amounts.reduce((a, b) => a + b, 0)).toBe(DEMO_RECEIPT.total);
    r.amounts.forEach((a, i) => { if (i !== r.absorber) expect(a % unit).toBe(0); });
  });

  it("balance tile: Riley owes Alex across both bills", () => {
    const [riley] = demoBalances();
    expect(riley.name).toBe("Riley");
    expect(riley.bills).toHaveLength(2);
    expect(riley.net).toBe(riley.bills.reduce((a, b) => a + b.amount, 0));
    expect(riley.net).toBe(2700 + 3174);
  });
});
