"use client";
import { useCallback, useEffect, useState } from "react";

// Chrome / Edge / Samsung Internet fire `beforeinstallprompt` when the site can be installed. It is not in
// the DOM typings, so the bit we use is declared here.
interface BeforeInstallPromptEvent extends Event {
  prompt(): Promise<void>;
  userChoice: Promise<{ outcome: "accepted" | "dismissed" }>;
}

export type Platform = "ios" | "android" | "desktop";

// What the "Get the app" card needs to know about this browser. `platform` is null until mounted, so the
// server render and the first client render match.
export function useInstallPrompt() {
  const [deferred, setDeferred] = useState<BeforeInstallPromptEvent | null>(null);
  const [installed, setInstalled] = useState(false);
  const [platform, setPlatform] = useState<Platform | null>(null);

  useEffect(() => {
    const ua = navigator.userAgent;
    // iPadOS reports itself as a Mac; a touch screen gives it away.
    const ios = /iPhone|iPad|iPod/.test(ua) || (/Macintosh/.test(ua) && navigator.maxTouchPoints > 1);
    const touch = /Android|Mobi/.test(ua) || window.matchMedia("(pointer: coarse)").matches;
    queueMicrotask(() => setPlatform(ios ? "ios" : touch ? "android" : "desktop"));

    const onPrompt = (e: Event) => {
      e.preventDefault(); // keep the browser's own mini-bar away; our button shows the prompt instead
      setDeferred(e as BeforeInstallPromptEvent);
    };
    const onInstalled = () => {
      setInstalled(true);
      setDeferred(null);
    };
    window.addEventListener("beforeinstallprompt", onPrompt);
    window.addEventListener("appinstalled", onInstalled);
    return () => {
      window.removeEventListener("beforeinstallprompt", onPrompt);
      window.removeEventListener("appinstalled", onInstalled);
    };
  }, []);

  const install = useCallback(async () => {
    if (!deferred) return;
    await deferred.prompt();
    const { outcome } = await deferred.userChoice;
    setDeferred(null); // a prompt can only be shown once
    if (outcome === "accepted") setInstalled(true);
  }, [deferred]);

  return { platform, canInstall: !!deferred, installed, install };
}
