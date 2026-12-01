"use client";
import { useState } from "react";
import { m, useReducedMotion } from "motion/react";
import { Check, Plus, Users } from "lucide-react";

import { DemoSettle } from "@/components/landing/live-demo";
import { PersonAvatar } from "@/components/person-avatar";
import { ClaimsBanner } from "@/components/split/ClaimsBanner";
import { SharesEditor } from "@/components/split/SharesEditor";
import { Segmented } from "@/components/ui/segmented";
import type { ShareEditor } from "@/hooks/use-share-editor";
import type { PendingClaim } from "@/lib/actions/shared";
import { formatMoney, centsToInput } from "@/lib/money";
import { DEMO_DATE, DEMO_PEOPLE, DEMO_RECEIPT } from "@/lib/split/demo";
import { defaultSettlement, markPaid, settleView } from "@/lib/split/settle";
import type { Settlement } from "@/types/domain";

const symbol = DEMO_RECEIPT.currency;
const money = (c: number) => formatMoney(c, symbol);

function ScreenTitle({ title, sub }: { title: string; sub: string }) {
  return (
    <div className="mb-4">
      <h3 className="text-xl font-black tracking-tight">{title}</h3>
      <p className="text-xs text-muted-foreground">{sub}</p>
    </div>
  );
}

/** Step 1: who's splitting (the Names step's look, without the phone book behind it). */
export function NamesScreen() {
  return (
    <div data-testid="story-names">
      <ScreenTitle title="Who's splitting?" sub="Pick your pals or a saved group" />
      <div className="mb-3 flex items-center gap-3 rounded-2xl border border-primary/40 bg-primary/10 p-3">
        <span className="grid size-9 place-items-center rounded-full bg-primary/20 text-primary">
          <Users className="size-4" />
        </span>
        <span className="min-w-0 flex-1">
          <span className="block text-sm font-bold">Friday dinner</span>
          <span className="block text-xs text-muted-foreground">Saved group · 3 people</span>
        </span>
        <Check className="size-4 text-primary" />
      </div>
      <ul className="space-y-2">
        {DEMO_PEOPLE.map((name, i) => (
          <li key={name} className="flex items-center gap-3 rounded-2xl bg-white/[0.07] px-3 py-2">
            <PersonAvatar name={name} />
            <span className="flex-1 text-sm font-semibold">
              {name} {i === 0 && <span className="text-xs font-normal text-muted-foreground">(you)</span>}
            </span>
            <Check className="size-4 text-success" />
          </li>
        ))}
      </ul>
      <div className="mt-3 flex items-center gap-2 rounded-2xl border border-dashed border-white/15 px-3 py-2.5 text-sm text-muted-foreground">
        <Plus className="size-4" /> Add a name
      </div>
    </div>
  );
}

/** Step 2: the receipt's items, read on the phone (the Review step's rows), with one sweep of the scan line. */
export function ItemsScreen({ active }: { active: boolean }) {
  const reduce = useReducedMotion();
  const subtotal = DEMO_RECEIPT.items.reduce((a, it) => a + it.totalPrice, 0);
  return (
    <div data-testid="story-items">
      <ScreenTitle title="Check the items" sub="Read on your phone · nothing uploaded" />
      <div className="relative overflow-hidden rounded-2xl glass">
        <div className="border-b border-white/8 bg-white/5 px-3 py-2 text-[11px] font-semibold text-muted-foreground">Extracted items · tap to edit</div>
        <ul className="divide-y divide-white/5">
          {DEMO_RECEIPT.items.map((it, i) => (
            <m.li
              key={it.name}
              initial={false}
              animate={active || reduce ? { opacity: 1, x: 0 } : { opacity: 0.25, x: -6 }}
              transition={{ delay: active && !reduce ? 0.15 + i * 0.12 : 0, duration: 0.3 }}
              className="flex items-center gap-2 px-3 py-2 text-xs"
            >
              <span className="min-w-0 flex-1 truncate">{it.name}</span>
              <span className="w-6 text-center text-muted-foreground">{it.quantity}</span>
              <span className="w-12 text-right font-mono tabular-nums">{centsToInput(it.totalPrice)}</span>
            </m.li>
          ))}
        </ul>
        {/* One sweep of the scan line, in CSS so reduced motion can switch it off (app/globals.css). */}
        {active && <div aria-hidden className="scan-once pointer-events-none absolute inset-x-0 h-8 bg-gradient-to-b from-transparent via-primary/35 to-transparent" />}
      </div>
      <dl className="mt-3 space-y-1 px-1 text-xs tabular-nums">
        <div className="flex justify-between text-muted-foreground"><dt>Items</dt><dd>{money(subtotal)}</dd></div>
        <div className="flex justify-between text-muted-foreground"><dt>Service and SST</dt><dd>{money(DEMO_RECEIPT.tax)}</dd></div>
        <div className="flex justify-between text-base font-black"><dt>Total to split</dt><dd>{money(DEMO_RECEIPT.total)}</dd></div>
      </dl>
      <p className="mt-2 px-1 text-xs font-semibold text-success">✓ Items + tax match the receipt total</p>
    </div>
  );
}

/** Step 3: the app's own share editor. Equal, or drag the sliders: the total always stays exact. */
export function SplitScreen({ editor }: { editor: ShareEditor }) {
  // The pinned phone remounts this screen when the visitor scrolls back: reopen on Custom if they'd moved a slider.
  const [mode, setMode] = useState<"equal" | "custom">(() =>
    Math.max(...editor.amounts) - Math.min(...editor.amounts) <= 1 ? "equal" : "custom",
  );
  return (
    <div data-testid="story-split">
      <ScreenTitle title="How to split" sub="Drag a slider: the others make room" />
      <Segmented
        value={mode}
        onValueChange={(v) => {
          if (v === "equal") editor.reset();
          setMode(v);
        }}
        label="How to split"
        options={[
          { value: "equal", label: "Equal" },
          { value: "custom", label: "Custom" },
        ]}
        className="mb-3"
      />
      <SharesEditor people={DEMO_PEOPLE} symbol={symbol} editor={editor} readOnly={mode === "equal"} />
    </div>
  );
}

/** Step 4: settle up, with a friend's "I've paid" waiting (the app's own claim banner). */
export function SettleScreen({ editor }: { editor: ShareEditor }) {
  const shares = DEMO_PEOPLE.map((name, i) => ({ name, amount: editor.amounts[i] }));
  const [paid, setPaid] = useState<Settlement["paid"]>({});
  const [dismissed, setDismissed] = useState(false);
  const settlement: Settlement = { ...defaultSettlement(shares, DEMO_PEOPLE[0]), paid };
  const view = settleView(shares, settlement, DEMO_DATE);
  const riley = view && view.ok ? view.transfers.find((t) => t.from === "Riley" && !t.paid) : undefined;
  const claims: PendingClaim[] =
    riley && !dismissed
      ? [{ id: "demo-claim", transferKey: riley.key, amount: riley.amount, createdAt: DEMO_DATE, from: { name: "Riley", username: "riley", avatarSeed: null } }]
      : [];

  return (
    <div data-testid="story-settle" className="space-y-3">
      <ScreenTitle title="Settle up" sub="You paid. Who owes you, and who's paid" />
      <ClaimsBanner
        claims={claims}
        symbol={symbol}
        onConfirm={() => riley && setPaid(markPaid(settlement, riley, DEMO_DATE).paid)}
        onReject={() => setDismissed(true)}
      />
      <div className="-mx-4">
        <DemoSettle shares={shares} paid={paid} setPaid={setPaid} />
      </div>
    </div>
  );
}
