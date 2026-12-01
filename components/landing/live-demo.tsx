"use client";
import { useMemo, useState } from "react";
import { ArrowRight, Check, Sparkles } from "lucide-react";

import { PersonAvatar } from "@/components/person-avatar";
import { ReceiptTicket } from "@/components/receipt/ReceiptTicket";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { formatMoney } from "@/lib/money";
import { DEMO_DATE, DEMO_PEOPLE, DEMO_PRESETS, DEMO_RECEIPT, DEMO_TITLE, runDemoSplit } from "@/lib/split/demo";
import { defaultSettlement, markPaid, settleView, unmarkPaid } from "@/lib/split/settle";
import { cn } from "@/lib/utils";
import type { Settlement } from "@/types/domain";

const ME = DEMO_PEOPLE[0];
const money = (c: number) => formatMoney(c, DEMO_RECEIPT.currency);
const subtotal = DEMO_RECEIPT.items.reduce((a, it) => a + it.totalPrice, 0);

// The landing page's live demo state: an instruction, the split the real engine makes of it, and the
// settle-up marks the visitor ticks. Nothing leaves the browser.
export function useLiveDemo() {
  const [draft, setDraft] = useState(DEMO_PRESETS[1]);
  const [instruction, setInstruction] = useState(DEMO_PRESETS[1]);
  const [paid, setPaid] = useState<Settlement["paid"]>({});
  // Bumped on every run, so the hero's "adds up" chip can pulse when the split changes.
  const [runs, setRuns] = useState(0);
  const outcome = useMemo(() => runDemoSplit(instruction), [instruction]);

  const run = (text: string) => {
    setDraft(text);
    setInstruction(text);
    setPaid({}); // new shares, new transfers
    setRuns((n) => n + 1);
  };
  return { draft, setDraft, instruction, outcome, paid, setPaid, run, runs };
}
export type Demo = ReturnType<typeof useLiveDemo>;

/** The "Try it yourself" card: type a split in plain words, or tap a preset. */
export function DemoInput({ demo }: { demo: Demo }) {
  const { draft, setDraft, instruction, outcome, run } = demo;
  return (
    <section aria-labelledby="demo-title" className="glass rounded-3xl p-5 ring-1 ring-white/5 sm:p-6">
      <div className="flex items-center gap-2">
        <Sparkles className="size-4 text-primary" />
        <h2 id="demo-title" className="type-card-title">Try it yourself</h2>
      </div>
      <p className="mt-1 text-sm text-muted-foreground">
        Say how {DEMO_PEOPLE.join(", ")} split this dinner. The receipt updates, worked out on your device.
      </p>

      <form
        className="mt-4 flex flex-col gap-2 sm:flex-row"
        onSubmit={(e) => {
          e.preventDefault();
          run(draft);
        }}
      >
        <label htmlFor="demo-instruction" className="sr-only">How to split the bill</label>
        <Input
          id="demo-instruction"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          maxLength={160}
          placeholder="Riley pays for the drinks, split the rest equally"
          className="h-11 flex-1"
        />
        <Button type="submit" className="shrink-0">
          Split it
          <ArrowRight />
        </Button>
      </form>

      <div className="mt-3 flex flex-wrap gap-2" aria-label="Examples">
        {DEMO_PRESETS.map((p) => (
          <button
            key={p}
            type="button"
            onClick={() => run(p)}
            aria-pressed={instruction === p}
            className={cn(
              "min-h-9 rounded-full border px-3 py-1.5 text-left text-xs font-medium transition-colors",
              instruction === p ? "border-primary/50 bg-primary/15 text-foreground" : "border-white/10 bg-white/5 text-muted-foreground hover:text-foreground",
            )}
          >
            {p}
          </button>
        ))}
      </div>

      <p className="mt-4 border-t border-white/10 pt-3 text-xs text-muted-foreground tabular-nums">
        {DEMO_RECEIPT.items.length} items {money(subtotal)} · service and SST {money(DEMO_RECEIPT.tax)} · total {money(DEMO_RECEIPT.total)}
      </p>
      <p role="status" className={cn("mt-1 text-xs font-medium", outcome.kind === "split" ? "text-success" : "text-warning")}>
        {outcome.kind === "ask" ? outcome.message : `${outcome.how}. Adds up to ${money(DEMO_RECEIPT.total)} exactly.`}
      </p>
    </section>
  );
}

/** The result on the app's own receipt ticket, with a settle-up the visitor can tick off. */
export function DemoTicket({ demo }: { demo: Demo }) {
  const { outcome, paid, setPaid } = demo;
  if (outcome.kind === "ask") {
    return (
      <div className="glass grid min-h-60 place-items-center rounded-3xl p-6 text-center ring-1 ring-white/5">
        <p className="max-w-xs text-sm text-muted-foreground">{outcome.message}</p>
      </div>
    );
  }
  const shares = outcome.result.splits;
  const rows = shares.map((s) => ({
    name: s.name,
    amount: s.amount,
    items: s.items,
    note: s.name === ME ? <span className="block text-xs text-muted-foreground">Paid the bill</span> : undefined,
  }));
  return (
    <ReceiptTicket title={DEMO_TITLE} date={DEMO_DATE} symbol={DEMO_RECEIPT.currency} rows={rows}>
      <DemoSettle shares={shares} paid={paid} setPaid={setPaid} />
    </ReceiptTicket>
  );
}

export function DemoSettle({ shares, paid, setPaid }: { shares: { name: string; amount: number }[]; paid: Settlement["paid"]; setPaid: (p: Settlement["paid"]) => void }) {
  const settlement: Settlement = { ...defaultSettlement(shares, ME), paid };
  const view = settleView(shares, settlement, DEMO_DATE);
  if (!view || !view.ok || view.transfers.length === 0) return null;
  const pct = view.owed ? Math.round((view.collected / view.owed) * 100) : 0;

  return (
    <div className="mx-4 mt-2 mb-4 space-y-3 rounded-2xl bg-surface-2/60 p-4">
      <div className="flex items-baseline justify-between gap-3">
        <h3 className="font-bold text-foreground">Settle up</h3>
        <p className="text-xs text-muted-foreground tabular-nums">
          {view.paidCount} of {view.transfers.length} paid
        </p>
      </div>
      <div>
        <div className="h-2 overflow-hidden rounded-full bg-white/10" role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100} aria-label="Collected">
          <div className="h-full rounded-full bg-success transition-[width] duration-300" style={{ width: `${pct}%` }} />
        </div>
        <p className="mt-1.5 text-xs text-muted-foreground tabular-nums">
          {money(view.collected)} of {money(view.owed)} collected · fewest transfers
        </p>
      </div>
      <ul className="space-y-2">
        {view.transfers.map((t) => (
          <li key={t.key} className="flex items-center gap-3">
            <PersonAvatar name={t.from} className="size-9" />
            <div className="min-w-0 flex-1">
              <p className={cn("truncate text-sm font-semibold", t.paid ? "text-muted-foreground line-through" : "text-foreground")}>
                {t.from} → {t.to}
              </p>
              <p className="text-xs text-muted-foreground tabular-nums">{money(t.amount)}</p>
            </div>
            <button
              type="button"
              aria-pressed={t.paid}
              aria-label={t.paid ? `Mark ${t.from} as not paid` : `Mark ${t.from} as paid`}
              onClick={() => setPaid((t.paid ? unmarkPaid(settlement, t.key) : markPaid(settlement, t, DEMO_DATE)).paid)}
              className={cn(
                "grid size-11 shrink-0 place-items-center rounded-full border transition-colors",
                t.paid ? "border-success bg-success text-black" : "border-white/15 text-muted-foreground hover:text-foreground",
              )}
            >
              <Check className="size-5" />
            </button>
          </li>
        ))}
      </ul>
      <p className="text-xs text-muted-foreground">In the app you also set a due date and nudge people on WhatsApp.</p>
    </div>
  );
}
