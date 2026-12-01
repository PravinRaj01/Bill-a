"use client";
import { useEffect, useState, type PointerEvent } from "react";
import Link from "next/link";
import { m, useReducedMotion } from "motion/react";
import { ArrowRight, BadgeCheck, Cpu, Lock, Smartphone, WifiOff } from "lucide-react";

import { DemoInput, DemoTicket, type Demo } from "@/components/landing/live-demo";
import { Button } from "@/components/ui/button";
import { formatMoney } from "@/lib/money";
import { DEMO_RECEIPT } from "@/lib/split/demo";

// The entrance is CSS (tw-animate-css), not motion: it starts as soon as the HTML arrives, so the headline
// never waits for JavaScript to become visible. Each item gets its own delay for the stagger.
const RISE = "animate-in fade-in slide-in-from-bottom-4 duration-500 motion-reduce:animate-none";
const delay = (i: number) => ({ animationDelay: `${50 + i * 70}ms`, animationFillMode: "both" as const });

// True statements only (no counts that go stale): each is a property of how the app is built.
const FACTS = [
  { icon: BadgeCheck, text: "Exact to the cent, every time" },
  { icon: Lock, text: "Receipts read on your phone, never uploaded" },
  { icon: WifiOff, text: "Works offline" },
  { icon: Smartphone, text: "Installs from the browser" },
];

// The top of the landing page: the pitch and the two ways in on the left with the live demo's input,
// and the app's real receipt ticket on the right, tilted towards the visitor, with chips that react to it.
export function Hero({ demo, onLogin }: { demo: Demo; onLogin: () => void }) {
  return (
    <>
      <section aria-labelledby="hero-title" className="mt-10 grid gap-12 md:grid-cols-2 lg:mt-14 lg:gap-16">
        <div className="min-w-0 space-y-6">
          <p className={`type-eyebrow text-primary ${RISE}`} style={delay(0)}>Bill splitting for groups</p>
          <h1 id="hero-title" className={`text-[clamp(2.4rem,6vw,4.25rem)] leading-[1.04] font-black tracking-[-0.035em] ${RISE}`} style={delay(1)}>
            Split the bill with friends, exactly.
            <br />
            <span className="text-primary [text-shadow:0_0_40px_rgb(255_107_87/0.35)]">If you have any.</span>
          </h1>
          <p className={`max-w-xl text-[clamp(1rem,2vw,1.15rem)] text-muted-foreground ${RISE}`} style={delay(2)}>
            Scan a receipt or type the amount, split it down to the cent, then keep track of who has paid you back. With DuitNow and WhatsApp built in.
          </p>
          <div className={`flex flex-col gap-3 sm:flex-row ${RISE}`} style={delay(3)}>
            <Button asChild size="lg" className="w-full sm:w-auto">
              <Link href="/dashboard">
                Try it now, no sign-up
                <ArrowRight />
              </Link>
            </Button>
            <Button size="lg" variant="outline" onClick={onLogin} className="w-full sm:w-auto">
              Log in or sign up
            </Button>
          </div>
          <p className={`text-xs text-muted-foreground ${RISE}`} style={delay(4)}>
            As a guest, your splits stay on this device. Sign up to keep history and share bills.
          </p>
          <div className={RISE} style={delay(5)}>
            <DemoInput demo={demo} />
          </div>
        </div>

        <div className="min-w-0 md:sticky md:top-6 md:self-start">
          <TiltedTicket demo={demo} />
        </div>
      </section>

      <ul
        aria-label="What's true about Bill.a"
        className="mt-14 flex flex-wrap justify-center gap-x-8 gap-y-3 border-y border-white/8 py-5 text-sm text-muted-foreground"
      >
        {FACTS.map(({ icon: Icon, text }, i) => (
          <li key={text} className={`flex items-center gap-2 ${RISE}`} style={delay(6 + i)}>
            <Icon className="size-4 text-primary" />
            {text}
          </li>
        ))}
      </ul>
    </>
  );
}

// The receipt with depth: a coral glow behind it, a slight 3D tilt that follows the pointer on desktop (flat
// on touch screens and under reduced motion), and chips around it that say what just happened.
function TiltedTicket({ demo }: { demo: Demo }) {
  const reduce = useReducedMotion();
  const [fine, setFine] = useState(false);
  const [tilt, setTilt] = useState({ x: 4, y: -6 });
  useEffect(() => {
    const mq = window.matchMedia("(pointer: fine) and (min-width: 768px)");
    const update = () => setFine(mq.matches);
    queueMicrotask(update);
    mq.addEventListener("change", update);
    return () => mq.removeEventListener("change", update);
  }, []);
  const tilting = fine && !reduce;

  const onMove = (e: PointerEvent<HTMLDivElement>) => {
    if (!tilting) return;
    const r = e.currentTarget.getBoundingClientRect();
    const px = (e.clientX - r.left) / r.width - 0.5;
    const py = (e.clientY - r.top) / r.height - 0.5;
    setTilt({ x: 4 - py * 6, y: -6 + px * 8 });
  };

  const total = formatMoney(DEMO_RECEIPT.total, DEMO_RECEIPT.currency);
  const ok = demo.outcome.kind === "split";

  return (
    <div
      className="relative animate-in fade-in slide-in-from-bottom-8 duration-700 motion-reduce:animate-none"
      style={{ perspective: 1400, animationDelay: "250ms", animationFillMode: "both" }}
      onPointerMove={onMove}
      onPointerLeave={() => setTilt({ x: 4, y: -6 })}
    >
      {/* coral light behind the ticket */}
      <div aria-hidden className="pointer-events-none absolute -inset-10 -z-10 rounded-full bg-[radial-gradient(closest-side,rgb(255_107_87/0.35),transparent)] blur-2xl" />

      <m.div
        animate={tilting ? { rotateX: tilt.x, rotateY: tilt.y } : { rotateX: 0, rotateY: 0 }}
        transition={{ type: "spring", stiffness: 120, damping: 18 }}
        style={{ transformStyle: "preserve-3d" }}
      >
        <DemoTicket demo={demo} />
      </m.div>

      {/* Chips: on wider screens only, so phones keep a clean ticket. */}
      <m.span
        key={`total-${demo.runs}`}
        initial={{ scale: 1 }}
        animate={reduce ? undefined : { scale: [1, 1.12, 1] }}
        transition={{ duration: 0.45 }}
        className={`absolute -top-4 left-4 hidden items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-bold shadow-lg backdrop-blur sm:flex ${ok ? "border-success/40 bg-success/15 text-success" : "border-warning/40 bg-warning/15 text-warning"}`}
      >
        <BadgeCheck className="size-3.5" />
        {ok ? `Adds up to ${total}` : demo.outcome.kind === "ask" ? "Needs a fix" : "Best guess"}
      </m.span>
      <span className="glass-strong absolute -top-4 right-4 hidden items-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-semibold text-foreground sm:flex">
        <Cpu className="size-3.5 text-primary" />
        Worked out on this device
      </span>
      <span className="glass-strong absolute -bottom-4 right-8 hidden items-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-semibold text-foreground sm:flex">
        No AI did the maths
      </span>
    </div>
  );
}
