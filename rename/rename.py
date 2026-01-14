import os
import random
import string

def random_name(length=12):
    return ''.join(random.choices(string.ascii_lowercase + string.digits, k=length))

root_dir = os.getcwd()

used_names = set()

for root, dirs, files in os.walk(root_dir):
    for filename in files:
        old_path = os.path.join(root, filename)

        base, ext = os.path.splitext(filename)

        if ext.lower() not in {".jpg", ".jpeg"}:
            continue

        while True:
            new_base = random_name()
            if new_base not in used_names:
                used_names.add(new_base)
                break

        new_filename = new_base + ext
        new_path = os.path.join(root, new_filename)

        os.rename(old_path, new_path)

print("Done. Renamed all jpg/jpeg files recursively.")
