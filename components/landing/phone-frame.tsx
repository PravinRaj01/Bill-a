import Image from "next/image";
import type { ReactNode } from "react";

import { cn } from "@/lib/utils";

// A plain CSS phone for the landing page's story: bezel, a notch, a status bar and the app's own header,
// with the screen's content inside. No device brand, no screenshot: what's inside is live components.
export function PhoneFrame({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <div className={cn("w-[min(100%,330px)] rounded-[2.75rem] border border-white/12 bg-black p-2 shadow-[0_40px_80px_-30px_rgb(255_107_87/0.45)]", className)}>
      <div className="relative flex aspect-[9/19] flex-col overflow-hidden rounded-[2.25rem] bg-background">
        <div aria-hidden className="flex items-center justify-between px-6 pt-3 text-[11px] font-semibold text-foreground/80">
          <span>9:41</span>
          <span className="h-5 w-20 rounded-full bg-black" />
          <span className="flex gap-1">
            <span className="h-2.5 w-4 rounded-sm bg-foreground/70" />
          </span>
        </div>
        <div className="flex items-center gap-2 px-5 pt-3 pb-2">
          <Image src="/logo.png" alt="" width={22} height={22} />
          <span className="text-sm font-black tracking-tight">
            Bill<span className="text-primary">.</span>a
          </span>
        </div>
        {/* Laid out at a real phone's width and scaled to fit, so the app's components wrap as they do on a phone. */}
        <div className="min-h-0 flex-1 overflow-hidden px-4 pb-4 [zoom:0.84]">{children}</div>
      </div>
    </div>
  );
}
