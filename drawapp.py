import tkinter as tk
from tkinter import messagebox
import numpy as np
from PIL import Image, ImageDraw, ImageOps


class DrawApp:
    def __init__(self, model):
        self.model = model

        self.root = tk.Tk()
        self.root.title("Rozpoznávání číslic (CNN)")
        self.root.resizable(False, False)

        self.canvas_size = 280
        self.canvas = tk.Canvas(
            self.root,
            width=self.canvas_size,
            height=self.canvas_size,
            bg="white",
            cursor="cross"
        )
        self.canvas.pack(padx=10, pady=10)

        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=5)

        self.button_predict = tk.Button(
            btn_frame, text="Předpovědět", command=self.predict, width=12, bg="#4CAF50", fg="white"
        )
        self.button_predict.pack(side=tk.LEFT, padx=5)

        self.button_clear = tk.Button(
            btn_frame, text="Smazat", command=self.clear, width=12
        )
        self.button_clear.pack(side=tk.LEFT, padx=5)

        self.result_label = tk.Label(
            self.root, text="Nakreslete číslici (0–9) a klikněte na Předpovědět", font=("Arial", 11)
        )
        self.result_label.pack(pady=10)

        self.canvas.bind("<B1-Motion>", self.paint)

        self.image = Image.new("L", (self.canvas_size, self.canvas_size), "white")
        self.draw = ImageDraw.Draw(self.image)

        self.root.mainloop()

    def paint(self, event):
        r = 10
        x1, y1 = (event.x - r), (event.y - r)
        x2, y2 = (event.x + r), (event.y + r)
        self.canvas.create_oval(x1, y1, x2, y2, fill="black", outline="black")
        self.draw.ellipse([x1, y1, x2, y2], fill="black")

    def clear(self):
        self.canvas.delete("all")
        self.draw.rectangle([0, 0, self.canvas_size, self.canvas_size], fill="white")
        self.result_label.config(text="Plátno vymazáno. Nakreslete další číslici.")

    def _preprocess_image(self) -> np.ndarray | None:
        inverted = ImageOps.invert(self.image)
        bbox = inverted.getbbox()

        if bbox is None:
            return None

        cropped = inverted.crop(bbox)

        width, height = cropped.size
        if width > height:
            new_w = 20
            new_h = max(1, int(round((20.0 / width) * height)))
        else:
            new_h = 20
            new_w = max(1, int(round((20.0 / height) * width)))

        resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

        final_img = Image.new("L", (28, 28), 0)
        paste_x = (28 - new_w) // 2
        paste_y = (28 - new_h) // 2
        final_img.paste(resized, (paste_x, paste_y))

        arr = np.array(final_img).astype("float32") / 255.0
        return arr.reshape(1, 28, 28, 1)

    def predict(self):
        processed = self._preprocess_image()
        if processed is None:
            messagebox.showwarning("Prázdné plátno", "Nejprve prosím nakreslete číslici.")
            return

        predictions = self.model.predict(processed, verbose=0)[0]
        top3_indices = np.argsort(predictions)[::-1][:3]

        best_digit = top3_indices[0]
        confidence = predictions[best_digit] * 100

        top3_text = " | ".join([f"{idx}: {predictions[idx]*100:.1f}%" for idx in top3_indices])
        self.result_label.config(
            text=f"Výsledek: {best_digit} ({confidence:.1f} %)\nTOP 3: {top3_text}"
        )
