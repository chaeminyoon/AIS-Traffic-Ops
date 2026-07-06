#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pyppeteer import launch


TABS = [
    ("connections", "01_system_connections", "System connections", 0),
    ("model-mgmt", "02_model_registry", "Model registry and production status", 0),
    ("model-arch", "03_model_architecture", "Model architecture and configuration", 0),
    ("training", "04_training_analysis", "Training convergence across model versions", 650),
    ("predict", "05_prediction_comparison", "Prediction comparison", 0),
]


async def wait_for_dashboard(page, timeout: int) -> None:
    await page.waitForSelector(".tab-btn", timeout=timeout * 1000)

    # Give the dashboard API calls and canvas charts enough time to populate.
    end = time.time() + timeout
    while time.time() < end:
        text = await page.evaluate("document.body.innerText")
        if "v16" in text or "Production Model" in text or "Model Registry" in text:
            return
        await asyncio.sleep(0.5)


def crop_for_gif(src: Path, dst: Path, caption: str, size: tuple[int, int]) -> None:
    img = Image.open(src).convert("RGB")
    target_w, target_h = size
    if img.width != target_w:
        ratio = target_w / img.width
        img = img.resize((target_w, int(img.height * ratio)), Image.Resampling.LANCZOS)
    if img.height < target_h:
        canvas = Image.new("RGB", (target_w, target_h), "white")
        canvas.paste(img, (0, 0))
        img = canvas
    else:
        img = img.crop((0, 0, target_w, target_h))

    band_h = 64
    overlay = Image.new("RGBA", (target_w, band_h), (20, 24, 32, 220))
    img_rgba = img.convert("RGBA")
    img_rgba.alpha_composite(overlay, (0, 0))
    draw = ImageDraw.Draw(img_rgba)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 24)
    except OSError:
        font = ImageFont.load_default()
    draw.text((28, 18), caption, fill=(255, 255, 255, 255), font=font)
    img_rgba.convert("RGB").save(dst)


async def capture(args) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    browser = await launch(
        headless=True,
        args=[
            "--no-sandbox",
            "--disable-setuid-sandbox",
            f"--window-size={args.width},{args.height}",
        ],
    )
    page = await browser.newPage()
    await page.setViewport({"width": args.width, "height": args.height, "deviceScaleFactor": 1})
    try:
        await page.goto(args.url, {"waitUntil": "networkidle2", "timeout": args.timeout * 1000})
        await wait_for_dashboard(page, args.timeout)

        frame_paths: list[Path] = []
        for tab_id, file_stem, caption, panel_scroll in TABS:
            selector = f'.tab-btn[data-tab="{tab_id}"]'
            await page.click(selector)
            await asyncio.sleep(3.0)
            await page.evaluate("window.scrollTo(0, 0)")
            if panel_scroll:
                await page.evaluate(
                    """(tabId, y) => {
                        const panel = document.querySelector(`#tab-${tabId}`);
                        if (panel) panel.scrollTop = y;
                    }""",
                    tab_id,
                    panel_scroll,
                )
            await asyncio.sleep(0.5)

            full_path = out_dir / f"{file_stem}.png"
            await page.screenshot({"path": str(full_path), "fullPage": True})

            frame_path = frames_dir / f"{file_stem}.jpg"
            crop_for_gif(full_path, frame_path, caption, (args.width, 900))
            frame_paths.append(frame_path)

        images = [Image.open(p).convert("P", palette=Image.Palette.ADAPTIVE) for p in frame_paths]
        gif_path = out_dir / "dashboard_walkthrough.gif"
        images[0].save(
            gif_path,
            save_all=True,
            append_images=images[1:],
            duration=1800,
            loop=0,
            optimize=True,
        )
        print(f"Saved {len(frame_paths)} dashboard screenshots to {out_dir}")
        print(f"Saved GIF: {gif_path}")
    finally:
        await browser.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://192.168.2.209:8501")
    parser.add_argument("--out", default="docs/media/dashboard")
    parser.add_argument("--timeout", type=int, default=20)
    parser.add_argument("--width", type=int, default=1440)
    parser.add_argument("--height", type=int, default=1050)
    args = parser.parse_args()
    asyncio.run(capture(args))


if __name__ == "__main__":
    main()
