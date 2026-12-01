"use client";
import { useState, type ReactNode } from "react";
import { m } from "motion/react";
import { Check, CloudOff, KeyRound, Lock, RefreshCw, ScanLine, UserPlus, X } from "lucide-react";

import { BalanceCard } from "@/components/balances/BalanceCard";
import { PersonAvatar } from "@/components/person-avatar";
import { Money } from "@/components/ui/money";
import { Segmented } from "@/components/ui/segmented";
import { Switch } from "@/components/ui/switch";
import { formatMoney } from "@/lib/money";
import { DEMO_PEOPLE, DEMO_RECEIPT, EXACT_CASES, cashShares, demoBalances, exactShares } from "@/lib/split/demo";
import { cn } from "@/lib/utils";

const symbol = DEMO_RECEIPT.currency;
const money = (c: number) => formatMoney(c, symbol);

// "What it does", shown rather than told: each tile runs the app's real code (apportion, cash rounding,
// balances across bills) or its real components, on sample data, in the browser. Nothing is sent anywhere.
export function FeatureBento() {
  return (
    <section aria-labelledby="features-title" className="mt-24">
      <p className="type-eyebrow text-primary">What it does</p>
      <h2 id="features-title" className="mt-1 text-[clamp(1.75rem,4vw,2.75rem)] font-black tracking-tight">Try the parts that matter</h2>
      <ul className="mt-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-6">
        <Tile className="lg:col-span-3" title="Exact to the cent" body="Leftover cents go to the fairest place, so shares always add up to the bill. Pick one that doesn't divide evenly.">
          <ExactTile />
        </Tile>
        <Tile className="lg:col-span-3" title="Cash-friendly rounding" body="Paying in cash? Everyone rounds to 5 sen or a ringgit, and one person absorbs the difference.">
          <RoundingTile />
        </Tile>
        <Tile className="lg:col-span-3" title="Balances across bills" body="What each person owes you over every bill, with one nudge and one Mark all paid.">
          <BalanceTile />
        </Tile>
        <Tile className="lg:col-span-3" title="Friends on Bill.a" body="Link a friend by @username or QR code. Bills with them show up on their phone, and they tap I've paid.">
          <FriendTile />
        </Tile>
        <Tile className="lg:col-span-2" title="Works offline" body="Bills save on the phone first and sync when you're back online.">
          <OfflineTile />
        </Tile>
        <Tile className="lg:col-span-2" title="Read on your phone" body="The receipt photo is read on the device. It never leaves it.">
          <ScanTile />
        </Tile>
        <Tile className="lg:col-span-2" title="Your own AI key, optional" body="Add a free Groq or Gemini key for harder sentences. It stays in your browser.">
          <KeyTile />
        </Tile>
      </ul>
    </section>
  );
}

function Tile({ title, body, className, children }: { title: string; body: string; className?: string; children: ReactNode }) {
  return (
    <m.li
      initial={{ opacity: 0, y: 14 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, amount: 0.3 }}
      transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
      className={cn("glass flex flex-col rounded-3xl p-5 ring-1 ring-white/5 sm:p-6", className)}
    >
      <h3 className="type-card-title">{title}</h3>
      <p className="mt-1 text-sm text-muted-foreground">{body}</p>
      <div className="mt-5 flex-1">{children}</div>
    </m.li>
  );
}

function ExactTile() {
  const [pick, setPick] = useState(0);
  const c = EXACT_CASES[pick];
  const shares = exactShares(c.total, c.people);
  return (
    <div data-testid="tile-exact" className="space-y-4">
      <div className="flex flex-wrap gap-2">
        {EXACT_CASES.map((x, i) => (
          <button
            key={x.label}
            type="button"
            aria-pressed={pick === i}
            onClick={() => setPick(i)}
            className={cn("min-h-9 rounded-full border px-3 text-xs font-semibold transition-colors", pick === i ? "border-primary/50 bg-primary/15 text-foreground" : "border-white/10 bg-white/5 text-muted-foreground hover:text-foreground")}
          >
            {x.label}
          </button>
        ))}
      </div>
      <ul className="space-y-2">
        {shares.map((cents, i) => (
          <li key={DEMO_PEOPLE[i]} className="flex items-center gap-3">
            <PersonAvatar name={DEMO_PEOPLE[i]} className="size-8" />
            <span className="flex-1 text-sm font-semibold">{DEMO_PEOPLE[i]}</span>
            <Money cents={cents} currency={symbol} className="text-lg font-bold" />
          </li>
        ))}
      </ul>
      <p className="flex items-center justify-between border-t border-white/10 pt-3 text-sm">
        <span className="text-muted-foreground">Together</span>
        <span className="flex items-center gap-1.5 font-bold text-success tabular-nums">
          {money(shares.reduce((a, b) => a + b, 0))} <Check className="size-4" />
        </span>
      </p>
    </div>
  );
}

const UNITS = [
  { value: "1", label: "Exact" },
  { value: "5", label: "5 sen" },
  { value: "100", label: "RM1" },
] as const;

function RoundingTile() {
  const [unit, setUnit] = useState<(typeof UNITS)[number]["value"]>("5");
  const r = cashShares(Number(unit));
  return (
    <div data-testid="tile-rounding" className="space-y-4">
      <Segmented value={unit} onValueChange={setUnit} label="Round to" options={[...UNITS]} />
      <p className="text-xs text-muted-foreground">An equal split of the {money(DEMO_RECEIPT.total)} dinner:</p>
      <ul className="space-y-2">
        {r.amounts.map((cents, i) => (
          <li key={DEMO_PEOPLE[i]} className="flex items-center gap-3">
            <PersonAvatar name={DEMO_PEOPLE[i]} className="size-8" />
            <span className="flex-1 text-sm font-semibold">
              {DEMO_PEOPLE[i]}
              {unit !== "1" && i === r.absorber && r.deltas[i] !== 0 && (
                <span className="ml-2 text-xs font-normal text-muted-foreground">absorbs {r.deltas[i] > 0 ? "+" : "−"}{money(Math.abs(r.deltas[i]))}</span>
              )}
            </span>
            <Money cents={cents} currency={symbol} className="text-lg font-bold" />
          </li>
        ))}
      </ul>
      <p className="flex items-center justify-between border-t border-white/10 pt-3 text-sm">
        <span className="text-muted-foreground">Together</span>
        <span className="flex items-center gap-1.5 font-bold text-success tabular-nums">
          {money(r.amounts.reduce((a, b) => a + b, 0))} <Check className="size-4" />
        </span>
      </p>
    </div>
  );
}

function BalanceTile() {
  const [person] = useState(() => demoBalances()[0]);
  const [settled, setSettled] = useState(false);
  const [note, setNote] = useState<string | null>(null);
  if (!person) return null;
  if (settled) {
    return (
      <div data-testid="tile-balance-settled" className="flex flex-col items-center gap-2 rounded-3xl border border-success/30 bg-success/10 p-6 text-center">
        <Check className="size-6 text-success" />
        <p className="font-bold">All settled with {person.name}</p>
        <button type="button" onClick={() => setSettled(false)} className="min-h-11 text-sm font-semibold text-muted-foreground underline underline-offset-4 hover:text-foreground">
          Undo
        </button>
      </div>
    );
  }
  return (
    // The card's bill rows link into the signed-in app; on the landing page they show a note instead.
    <div
      data-testid="tile-balance"
      onClickCapture={(e) => {
        if ((e.target as HTMLElement).closest("a")) {
          e.preventDefault();
          setNote("In the app, each bill opens its receipt.");
        }
      }}
    >
      <ul>
        <BalanceCard
          person={person}
          busy={false}
          claimBills={{}}
          onNudge={() => setNote(`In the app this opens WhatsApp with what ${person.name} owes on each bill.`)}
          onSettle={() => setSettled(true)}
        />
      </ul>
      {note && <p role="status" className="mt-2 px-1 text-xs text-muted-foreground">{note}</p>}
    </div>
  );
}

function FriendTile() {
  const [state, setState] = useState<"pending" | "friends" | "declined">("pending");
  return (
    <div data-testid="tile-friend" className="space-y-3">
      <div className="flex items-center gap-3 rounded-2xl bg-white/[0.07] p-3">
        <PersonAvatar name="Sam" className="size-10" />
        <span className="min-w-0 flex-1">
          <span className="block text-sm font-bold">Sam</span>
          <span className="block text-xs text-muted-foreground">@sam · wants to be friends</span>
        </span>
        {state === "pending" ? (
          <>
            <button type="button" onClick={() => setState("friends")} className="flex min-h-10 items-center gap-1 rounded-full bg-primary px-4 text-sm font-bold text-primary-foreground">
              <UserPlus className="size-4" /> Accept
            </button>
            <button type="button" aria-label="Decline Sam" onClick={() => setState("declined")} className="grid size-10 place-items-center rounded-full text-muted-foreground hover:bg-white/10">
              <X className="size-4" />
            </button>
          </>
        ) : (
          <button type="button" onClick={() => setState("pending")} className="min-h-10 rounded-full px-3 text-xs font-semibold text-muted-foreground hover:bg-white/5">
            Undo
          </button>
        )}
      </div>
      <p role="status" className="px-1 text-xs text-muted-foreground">
        {state === "friends"
          ? "You and Sam are friends. Bills you split together now show up in Sam's History."
          : state === "declined"
            ? "Declined."
            : "Found by their exact @username: nobody can browse who's on Bill.a."}
      </p>
    </div>
  );
}

function OfflineTile() {
  const [offline, setOffline] = useState(true);
  return (
    <div data-testid="tile-offline" className="space-y-3">
      <label className="flex min-h-11 items-center justify-between gap-3 rounded-2xl bg-white/[0.07] px-3">
        <span className="flex items-center gap-2 text-sm font-semibold">
          <CloudOff className="size-4 text-muted-foreground" /> No signal
        </span>
        <Switch checked={offline} onCheckedChange={setOffline} aria-label="No signal" />
      </label>
      <div className="flex items-center gap-3 rounded-2xl border border-white/10 p-3">
        <span className="min-w-0 flex-1">
          <span className="block text-sm font-bold">Hawker dinner</span>
          <span className="block text-xs text-muted-foreground">{money(DEMO_RECEIPT.total)} · saved</span>
        </span>
        {offline ? (
          <span className="flex items-center gap-1 rounded-full bg-warning/15 px-2.5 py-1 text-xs font-semibold text-warning">On this phone</span>
        ) : (
          <span className="flex items-center gap-1 rounded-full bg-success/15 px-2.5 py-1 text-xs font-semibold text-success">
            <RefreshCw className="size-3" /> Synced
          </span>
        )}
      </div>
    </div>
  );
}

function ScanTile() {
  return (
    <div data-testid="tile-scan" className="relative mx-auto w-40 overflow-hidden rounded-xl bg-[#f4efe6] p-3 font-mono text-[9px] leading-relaxed text-neutral-700">
      <p className="text-center font-bold">HAWKER CORNER</p>
      {DEMO_RECEIPT.items.slice(0, 4).map((it) => (
        <p key={it.name} className="flex justify-between gap-2">
          <span className="truncate">{it.name}</span>
          <span>{(it.totalPrice / 100).toFixed(2)}</span>
        </p>
      ))}
      <p className="mt-1 flex justify-between border-t border-dashed border-neutral-400 pt-1 font-bold">
        <span>TOTAL</span>
        <span>{(DEMO_RECEIPT.total / 100).toFixed(2)}</span>
      </p>
      <div aria-hidden className="scan-sweep pointer-events-none absolute inset-x-0 h-6 bg-gradient-to-b from-transparent via-[rgb(255_107_87/0.45)] to-transparent" />
      <span className="absolute right-1.5 bottom-1.5 flex items-center gap-1 rounded-full bg-black/80 px-2 py-0.5 text-[9px] font-semibold text-white">
        <Lock className="size-2.5" /> on device
      </span>
      <ScanLine aria-hidden className="absolute top-1.5 right-1.5 size-3 text-primary" />
    </div>
  );
}

function KeyTile() {
  return (
    <div data-testid="tile-key" className="space-y-2">
      <div className="flex items-center gap-2 rounded-2xl glass-inset px-3 py-2.5 font-mono text-sm text-muted-foreground">
        <KeyRound className="size-4 shrink-0 text-primary" />
        <span className="truncate">gsk_••••••••••••</span>
      </div>
      <p className="flex items-center gap-1.5 px-1 text-xs font-semibold text-success">
        <Lock className="size-3" /> Stays in this browser. Only sent to the provider.
      </p>
      <p className="px-1 text-xs text-muted-foreground">Without one, the on-device rules handle clear sentences, like the demo at the top.</p>
    </div>
  );
}
