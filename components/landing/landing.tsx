"use client";
import Image from "next/image";
import Link from "next/link";
import { ArrowRight } from "lucide-react";

import { Button } from "@/components/ui/button";
import { FeatureBento } from "@/components/landing/feature-bento";
import { GetTheApp } from "@/components/landing/get-the-app";
import { Hero } from "@/components/landing/hero";
import { useLiveDemo } from "@/components/landing/live-demo";
import { ScrollStory } from "@/components/landing/scroll-story";

const REPO_URL = "https://github.com/PravinRaj01/Bill-a";

const STACK = ["Next.js 16", "React 19", "TypeScript", "Tailwind CSS 4", "Neon Postgres", "Drizzle", "tesseract.js"];

// The page a browser visitor sees at / before signing in: the app itself, working on sample data, then how
// to get it. Signed-in users never see it (lib/auth.config.ts sends them to /dashboard) and neither does
// the installed app (components/landing/home-view.tsx). `.landing-root` is hidden in standalone mode by CSS
// so the installed app doesn't flash it before hydration.
export function Landing({ onLogin }: { onLogin: () => void }) {
  const demo = useLiveDemo();
  return (
    <main className="landing-root mx-auto w-full max-w-6xl overflow-x-clip px-4 pb-16 pt-6 sm:px-6 lg:pt-10">
      <nav className="flex items-center justify-between gap-4">
        <Link href="/" className="flex items-center gap-2" aria-label="Bill.a home">
          <Image src="/logo.png" alt="" width={36} height={36} priority />
          <span className="text-lg font-black tracking-tight">
            Bill<span className="text-primary">.</span>a
          </span>
        </Link>
        <Button variant="ghost" onClick={onLogin}>Log in</Button>
      </nav>

      <Hero demo={demo} onLogin={onLogin} />
      <ScrollStory />
      <FeatureBento />

      {/* Get the app: install button, Add to Home Screen steps or a QR code, depending on the device */}
      <div className="mt-24">
        <GetTheApp />
      </div>

      {/* How it's built */}
      <section aria-labelledby="built-title" className="glass mt-6 rounded-3xl p-6 ring-1 ring-white/5 sm:p-8">
        <p className="type-eyebrow text-primary">Under the hood</p>
        <h2 id="built-title" className="mt-1 text-[clamp(1.5rem,3.5vw,2.25rem)] font-black tracking-tight">How it&apos;s built</h2>
        <p className="mt-2 max-w-2xl text-sm text-muted-foreground">
          A Next.js app with the receipt scanning and the maths on your device, and Postgres for history and shared bills. Everything on this
          page runs the app&apos;s own code. The code is public.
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

      <footer className="mt-20 flex flex-col items-center gap-4 text-center">
        <h2 className="text-[clamp(1.5rem,3.5vw,2.25rem)] font-black tracking-tight">Next dinner&apos;s on Bill.a</h2>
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

// lucide dropped brand icons, so the GitHub mark is inline.
function GitHubMark() {
  return (
    <svg viewBox="0 0 24 24" aria-hidden className="size-4" fill="currentColor">
      <path d="M12 .5a11.5 11.5 0 0 0-3.64 22.41c.58.1.79-.25.79-.56v-2c-3.2.7-3.88-1.37-3.88-1.37-.52-1.33-1.28-1.69-1.28-1.69-1.05-.72.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.03 1.77 2.7 1.26 3.36.96.1-.75.4-1.26.73-1.55-2.55-.29-5.24-1.28-5.24-5.69 0-1.26.45-2.29 1.19-3.1-.12-.29-.52-1.46.11-3.05 0 0 .97-.31 3.17 1.18a11 11 0 0 1 5.77 0c2.2-1.49 3.17-1.18 3.17-1.18.63 1.59.23 2.76.11 3.05.74.81 1.19 1.84 1.19 3.1 0 4.42-2.7 5.4-5.26 5.68.41.36.78 1.06.78 2.14v3.17c0 .31.21.67.8.56A11.5 11.5 0 0 0 12 .5Z" />
    </svg>
  );
}
