"use client";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { AnimatePresence, m, useReducedMotion } from "motion/react";

import { PhoneFrame } from "@/components/landing/phone-frame";
import { ItemsScreen, NamesScreen, SettleScreen, SplitScreen } from "@/components/landing/story-screens";
import { useShareEditor } from "@/hooks/use-share-editor";
import { DEMO_PEOPLE, DEMO_RECEIPT } from "@/lib/split/demo";
import { cn } from "@/lib/utils";

const STEPS = [
  { title: "Add who's splitting", body: "Pick from your pals or a saved group. The people you split with don't need the app." },
  { title: "Scan the receipt", body: "Take a photo and the items are read on your phone, then checked against the printed total. Or just type one amount." },
  { title: "Choose how to split", body: "Equal, custom shares, percentages or plain words. Drag one person's share and the others make room, to the cent." },
  { title: "Get paid back", body: "Bill.a works out the fewest transfers. Friends tap “I’ve paid”, you confirm, and everyone sees what's left." },
];

// "How it works" as a story: on wide screens the step texts scroll past a pinned phone whose screen follows
// the step in the middle of the viewport; on phones each step shows its own screen inline. Steps 3 and 4
// share one share editor, so dragging a slider changes who owes what in the settle-up.
export function ScrollStory() {
  const editor = useShareEditor(DEMO_PEOPLE, DEMO_RECEIPT.total);
  const [active, setActive] = useState(0);
  const refs = useRef<(HTMLLIElement | null)[]>([]);
  const reduce = useReducedMotion();

  useEffect(() => {
    // The step crossing the middle band of the viewport is the active one.
    const io = new IntersectionObserver(
      (entries) => {
        for (const e of entries) if (e.isIntersecting) setActive(Number((e.target as HTMLElement).dataset.step));
      },
      { rootMargin: "-45% 0px -45% 0px" },
    );
    refs.current.forEach((el) => el && io.observe(el));
    return () => io.disconnect();
  }, []);

  const screen = (i: number, isActive: boolean): ReactNode =>
    [<NamesScreen key="n" />, <ItemsScreen key="i" active={isActive} />, <SplitScreen key="s" editor={editor} />, <SettleScreen key="t" editor={editor} />][i];

  return (
    <section aria-labelledby="story-title" className="mt-24">
      <p className="type-eyebrow text-primary">How it works</p>
      <h2 id="story-title" className="mt-1 text-[clamp(1.75rem,4vw,2.75rem)] font-black tracking-tight">From the bill to everyone paid</h2>

      <div className="mt-8 md:grid md:grid-cols-[minmax(0,1fr)_auto] md:gap-16">
        <ol className="md:pb-[12vh]">
          {STEPS.map((s, i) => (
            <li
              key={s.title}
              ref={(el) => {
                refs.current[i] = el;
              }}
              data-step={i}
              className="flex flex-col justify-center py-8 md:min-h-[75vh] md:py-0"
            >
              <div className={cn("max-w-md transition-opacity duration-300", "md:opacity-40", active === i && "md:opacity-100")}>
                <span className="grid size-10 place-items-center rounded-full bg-primary text-sm font-black text-primary-foreground">{i + 1}</span>
                <h3 className="mt-4 text-[clamp(1.4rem,3vw,2rem)] font-black tracking-tight">{s.title}</h3>
                <p className="mt-2 text-muted-foreground">{s.body}</p>
              </div>
              {/* Phones: the screen right under its step. */}
              <div className="mt-6 flex justify-center md:hidden">
                <PhoneFrame>{screen(i, true)}</PhoneFrame>
              </div>
            </li>
          ))}
        </ol>

        {/* Wide screens: one pinned phone that follows the active step, with a progress rail. */}
        <div className="hidden md:block">
          <div className="sticky top-[12vh] flex items-center gap-6">
            <PhoneFrame className="w-[330px]">
              <AnimatePresence mode="wait" initial={false}>
                <m.div
                  key={active}
                  data-testid="story-screen"
                  data-active={active}
                  initial={reduce ? false : { opacity: 0, y: 24 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={reduce ? undefined : { opacity: 0, y: -24 }}
                  transition={{ duration: 0.3, ease: [0.22, 1, 0.36, 1] }}
                >
                  {screen(active, true)}
                </m.div>
              </AnimatePresence>
            </PhoneFrame>
            <ol aria-label="Progress" className="flex flex-col gap-3">
              {STEPS.map((s, i) => (
                <li key={s.title} aria-current={active === i ? "step" : undefined}>
                  <span className="sr-only">{`Step ${i + 1} of ${STEPS.length}: ${s.title}`}</span>
                  <span aria-hidden className={cn("block w-1.5 rounded-full transition-all duration-300", i <= active ? "bg-primary" : "bg-white/15", active === i ? "h-8" : "h-3")} />
                </li>
              ))}
            </ol>
          </div>
        </div>
      </div>
    </section>
  );
}
