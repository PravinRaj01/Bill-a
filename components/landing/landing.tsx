import Image from "next/image";
import Link from "next/link";
import { ArrowRight, Calculator, HandCoins, MessageSquareText, ScanLine, Users, WifiOff } from "lucide-react";

import { Button } from "@/components/ui/button";
import { GetTheApp } from "@/components/landing/get-the-app";

const REPO_URL = "https://github.com/PravinRaj01/Bill-a";

// Same claims as the README's Features table, shortened. Six cards: under Miller's seven.
const FEATURES = [
  { icon: Calculator, title: "Exact to the cent", body: "Every share is worked out once, in whole cents, so the bill always adds up to the printed total." },
  { icon: ScanLine, title: "Scans on your phone", body: "The receipt is read on your device and the photo is never uploaded. After one visit it works with no signal." },
  { icon: MessageSquareText, title: "Split in plain words", body: "“Riley pays for the drinks, split the rest equally.” The app does the maths, never the AI." },
  { icon: HandCoins, title: "Settle up", body: "Get the fewest transfers, mark each one paid, set a due date and nudge people on WhatsApp." },
  { icon: Users, title: "Shared with friends", body: "Link a friend by @username or QR code. They see their share and tap I’ve paid, you confirm it." },
  { icon: WifiOff, title: "Works offline", body: "Install it like an app. Bills save on the phone first and sync when you are back online." },
];

const STEPS = [
  { title: "Add who is splitting", body: "Pick from your pals or type names. No accounts needed for them." },
  { title: "Scan or enter the amount", body: "Photograph the receipt for its items, or type one total for a quick split." },
  { title: "Choose how to split", body: "Equal, custom shares, percentages or plain words. Then send everyone their part." },
];

const SCREENS = [
  { src: "/landing/home.webp", w: 600, h: 1298, label: "Home", alt: "Bill.a home screen: a greeting, Scan receipt and Quick split tiles, a Pals row, what you are owed and the latest bill" },
  { src: "/landing/receipt.webp", w: 600, h: 1298, label: "A saved bill", alt: "A saved bill as a receipt: the total, each person's share, who paid and the settle-up controls" },
  { src: "/landing/balances.webp", w: 600, h: 723, label: "Balances", alt: "Balances: who owes you across bills, with a Nudge and a Mark all paid button" },
];

const STACK = ["Next.js 16", "React 19", "TypeScript", "Tailwind CSS 4", "Neon Postgres", "Drizzle", "tesseract.js"];

// The page a browser visitor sees at / before signing in: what Bill.a is, how to try it, and how to install
// it. Signed-in users never see it (lib/auth.config.ts sends them to /dashboard) and neither does the
// installed app (components/landing/home-view.tsx). `.landing-root` is hidden in standalone mode by CSS
// so the installed app doesn't flash it before hydration.
export function Landing({ onLogin }: { onLogin: () => void }) {
  return (
    <main className="landing-root mx-auto w-full max-w-6xl px-4 pb-16 pt-6 sm:px-6 lg:pt-10 animate-in fade-in duration-500">
      <nav className="flex items-center justify-between gap-4">
        <Link href="/" className="flex items-center gap-2" aria-label="Bill.a home">
          <Image src="/logo.png" alt="" width={36} height={36} priority />
          <span className="text-lg font-black tracking-tight">
            Bill<span className="text-primary">.</span>a
          </span>
        </Link>
        <Button variant="ghost" onClick={onLogin}>Log in</Button>
      </nav>

      {/* Hero: what it is, the two ways in, and getting the app */}
      <section aria-labelledby="hero-title" className="mt-10 grid items-center gap-10 md:grid-cols-[1.15fr_0.85fr] lg:mt-16">
        <div className="min-w-0 space-y-6">
          <p className="type-eyebrow text-primary">Bill splitting for groups</p>
          <h1 id="hero-title" className="text-[clamp(2.25rem,6vw,4rem)] font-black leading-[1.05] tracking-tight">
            Split it exactly.
            <br />
            <span className="text-primary">Know who has paid.</span>
          </h1>
          <p className="max-w-xl text-[clamp(1rem,2vw,1.15rem)] text-muted-foreground">
            Scan a receipt or type the amount, split it down to the cent, then keep track of who has paid you back. With DuitNow and WhatsApp built in.
          </p>
          <div className="flex flex-col gap-3 sm:flex-row">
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
          <p className="text-xs text-muted-foreground">As a guest, your splits stay on this device. Sign up to keep history and share bills.</p>
          <GetTheApp />
        </div>

        <div className="hidden justify-center md:flex">
          <PhoneShot {...SCREENS[0]} priority className="w-[min(100%,300px)]" />
        </div>
      </section>

      {/* How it works: three numbered steps */}
      <section aria-labelledby="how-title" className="mt-20">
        <SectionHeading id="how-title" eyebrow="How it works" title="Three steps to a fair split" />
        <ol className="mt-6 grid gap-4 md:grid-cols-3">
          {STEPS.map((s, i) => (
            <li key={s.title} className="glass rounded-3xl p-5 ring-1 ring-white/5">
              <span className="grid size-9 place-items-center rounded-full bg-primary text-sm font-black text-primary-foreground">{i + 1}</span>
              <h3 className="type-card-title mt-4">{s.title}</h3>
              <p className="mt-1 text-sm text-muted-foreground">{s.body}</p>
            </li>
          ))}
        </ol>
      </section>

      {/* Real screenshots: a swipe row on phones, side by side from tablet up */}
      <section aria-labelledby="screens-title" className="mt-20">
        <SectionHeading id="screens-title" eyebrow="The app" title="What it looks like" />
        <ul className="-mx-4 mt-6 flex snap-x snap-mandatory gap-4 overflow-x-auto px-4 pb-2 sm:mx-0 sm:grid sm:grid-cols-3 sm:items-start sm:overflow-visible sm:px-0">
          {SCREENS.map((s) => (
            <li key={s.src} className="w-[70%] shrink-0 snap-center sm:w-auto">
              <PhoneShot {...s} />
              <p className="mt-3 text-center text-sm font-medium text-muted-foreground">{s.label}</p>
            </li>
          ))}
        </ul>
      </section>

      {/* Features */}
      <section aria-labelledby="features-title" className="mt-20">
        <SectionHeading id="features-title" eyebrow="What it does" title="Built for real dinners, not spreadsheets" />
        <ul className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {FEATURES.map(({ icon: Icon, title, body }) => (
            <li key={title} className="glass rounded-3xl p-5 ring-1 ring-white/5">
              <span className="grid size-10 place-items-center rounded-2xl bg-primary/15 text-primary">
                <Icon className="size-5" />
              </span>
              <h3 className="type-card-title mt-4">{title}</h3>
              <p className="mt-1 text-sm text-muted-foreground">{body}</p>
            </li>
          ))}
        </ul>
      </section>

      {/* How it's built */}
      <section aria-labelledby="built-title" className="glass mt-20 rounded-3xl p-6 ring-1 ring-white/5 sm:p-8">
        <SectionHeading id="built-title" eyebrow="Under the hood" title="How it's built" />
        <p className="mt-2 max-w-2xl text-sm text-muted-foreground">
          A Next.js app with the receipt scanning and the maths on your device, and Postgres for history and shared bills. The code is public.
        </p>
        <ul className="mt-5 flex flex-wrap gap-2">
          {STACK.map((t) => (
            <li key={t} className="rounded-full border border-white/10 bg-white/5 px-3 py-1.5 text-xs font-semibold">{t}</li>
          ))}
        </ul>
        <div className="mt-6 flex flex-col gap-3 sm:flex-row sm:items-center">
          <Button asChild variant="outline" className="w-full sm:w-auto">
            <a href={REPO_URL} target="_blank" rel="noreferrer">
              <GitHubMark />
              View the code on GitHub
            </a>
          </Button>
          <p className="text-xs text-muted-foreground">Source-available under the PolyForm Noncommercial licence.</p>
        </div>
      </section>

      <footer className="mt-16 flex flex-col items-center gap-4 text-center">
        <Button asChild size="lg" className="w-full sm:w-auto">
          <Link href="/dashboard">
            Start a split
            <ArrowRight />
          </Link>
        </Button>
        <p className="text-xs text-muted-foreground">Bill.a by Pravin Raj</p>
      </footer>
    </main>
  );
}

function SectionHeading({ id, eyebrow, title }: { id: string; eyebrow: string; title: string }) {
  return (
    <div>
      <p className="type-eyebrow text-primary">{eyebrow}</p>
      <h2 id={id} className="mt-1 text-[clamp(1.5rem,3.5vw,2.25rem)] font-black tracking-tight">{title}</h2>
    </div>
  );
}

function PhoneShot({ src, w, h, alt, priority, className = "" }: { src: string; w: number; h: number; alt: string; priority?: boolean; className?: string }) {
  return (
    <div className={`overflow-hidden rounded-[2rem] border border-white/10 bg-black p-1.5 shadow-[0_24px_60px_-20px_rgb(255_107_87/0.35)] ${className}`}>
      <Image src={src} width={w} height={h} alt={alt} priority={priority} sizes="(min-width: 640px) 300px, 70vw" className="h-auto w-full rounded-[1.6rem]" />
    </div>
  );
}

// lucide dropped brand icons, so the GitHub mark is inline.
function GitHubMark() {
  return (
    <svg viewBox="0 0 24 24" aria-hidden className="size-4" fill="currentColor">
      <path d="M12 .5a11.5 11.5 0 0 0-3.64 22.41c.58.1.79-.25.79-.56v-2c-3.2.7-3.88-1.37-3.88-1.37-.52-1.33-1.28-1.69-1.28-1.69-1.05-.72.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.03 1.77 2.7 1.26 3.36.96.1-.75.4-1.26.73-1.55-2.55-.29-5.24-1.28-5.24-5.69 0-1.26.45-2.29 1.19-3.1-.12-.29-.52-1.46.11-3.05 0 0 .97-.31 3.17 1.18a11 11 0 0 1 5.77 0c2.2-1.49 3.17-1.18 3.17-1.18.63 1.59.23 2.76.11 3.05.74.81 1.19 1.84 1.19 3.1 0 4.42-2.7 5.4-5.26 5.68.41.36.78 1.06.78 2.14v3.17c0 .31.21.67.8.56A11.5 11.5 0 0 0 12 .5Z" />
    </svg>
  );
}
