import os
from PIL import Image

def resize_short_side(img: Image.Image, short_side: int) -> Image.Image:
    w, h = img.size
    if w <= 0 or h <= 0:
        raise ValueError("Invalid image size")

    if w < h:
        new_w = short_side
        new_h = int(h * short_side / w)
    else:
        new_h = short_side
        new_w = int(w * short_side / h)

    return img.resize((new_w, new_h), Image.BICUBIC)


def main():
    input_dir = os.getcwd()
    output_dir = os.path.join(input_dir, "resized")

    os.makedirs(output_dir, exist_ok=True)

    exts = {".jpg", ".jpeg"}
    count = 0

    for fname in os.listdir(input_dir):
        ext = os.path.splitext(fname)[1].lower()
        if ext not in exts:
            continue

        in_path = os.path.join(input_dir, fname)
        out_name = os.path.splitext(fname)[0] + ".jpg"
        out_path = os.path.join(output_dir, out_name)

        try:
            with Image.open(in_path) as img:
                img = img.convert("RGB")
                img_resized = resize_short_side(img, 286)
                img_resized.save(out_path, "JPEG", quality=95, subsampling=0)
                count += 1
        except Exception as e:
            print(f"[skip] {fname}: {e}")

    print(f"Completed: {count} photos")
    print(f"outdir：{output_dir}")


if __name__ == "__main__":
    main()
