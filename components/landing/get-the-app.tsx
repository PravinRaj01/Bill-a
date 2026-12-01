"use client";
import { CheckCircle2, Download, Share, SquarePlus } from "lucide-react";
import { QRCodeSVG } from "qrcode.react";

import { Button } from "@/components/ui/button";
import { useInstallPrompt } from "@/hooks/use-install-prompt";

const SITE_URL = "https://bill-a.vercel.app";

// "Get the app": Bill.a is a PWA, so this replaces an app-store badge. What it offers depends on the device:
// the browser's own install prompt where there is one (Android, Chrome and Edge on desktop), the
// Share > Add to Home Screen steps on iPhone and iPad (Safari has no prompt), and a QR code on desktop
// so the visitor can open it on their phone.
export function GetTheApp() {
  const { platform, canInstall, installed, install } = useInstallPrompt();

  return (
    <section aria-labelledby="get-app-title" className="glass rounded-3xl p-5 ring-1 ring-white/5 sm:p-6">
      <h2 id="get-app-title" className="type-card-title">Get the app</h2>
      <p className="mt-1 text-sm text-muted-foreground">Installs in seconds, works offline, no app store.</p>

      <div className="mt-4">
        {installed ? (
          <p className="flex items-center gap-2 text-sm font-medium text-success">
            <CheckCircle2 className="size-5" />
            Installed. Open Bill.a from your home screen.
          </p>
        ) : platform === "ios" ? (
          <ol className="grid gap-3 text-sm">
            <IosStep n={1} icon={<Share className="size-4" />}>Tap <strong>Share</strong> in Safari&apos;s toolbar</IosStep>
            <IosStep n={2} icon={<SquarePlus className="size-4" />}>Choose <strong>Add to Home Screen</strong></IosStep>
            <IosStep n={3} icon={<CheckCircle2 className="size-4" />}>Tap <strong>Add</strong>. Bill.a opens like an app</IosStep>
          </ol>
        ) : (
          <div className="flex flex-col gap-4 sm:flex-row sm:items-center">
            {canInstall ? (
              <Button size="lg" onClick={install} className="w-full sm:w-auto">
                <Download />
                Install Bill.a
              </Button>
            ) : platform === "android" ? (
              <p className="text-sm text-muted-foreground">
                Open your browser menu <span aria-hidden>(⋮)</span> and choose <strong className="text-foreground">Install app</strong> or{" "}
                <strong className="text-foreground">Add to Home screen</strong>.
              </p>
            ) : null}
            {platform === "desktop" && (
              <div className="flex items-center gap-4">
                <div className="shrink-0 rounded-xl bg-white p-2">
                  <QRCodeSVG value={SITE_URL} size={96} level="M" marginSize={0} title="Open Bill.a on your phone" />
                </div>
                <p className="text-sm text-muted-foreground">
                  <strong className="block text-foreground">Best on your phone</strong>
                  Scan with your camera to open it there, then add it to your home screen.
                </p>
              </div>
            )}
          </div>
        )}
      </div>
    </section>
  );
}

function IosStep({ n, icon, children }: { n: number; icon: React.ReactNode; children: React.ReactNode }) {
  return (
    <li className="flex items-center gap-3">
      <span className="grid size-8 shrink-0 place-items-center rounded-full bg-primary/15 text-xs font-bold text-primary">{n}</span>
      <span className="text-muted-foreground [&_strong]:text-foreground">{children}</span>
      <span className="ml-auto text-muted-foreground" aria-hidden>{icon}</span>
    </li>
  );
}
