import type { Metadata } from "next"
import "./styles.css"

export const metadata: Metadata = {
  title: "Stereo Depth Lab",
  description: "Explore how a pair of images becomes a map of real-world depth.",
}

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>
}

