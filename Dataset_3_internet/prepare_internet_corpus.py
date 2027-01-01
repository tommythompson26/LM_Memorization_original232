
import os
import re
import html
from warcio.archiveiterator import ArchiveIterator

# --------------------------------------------------
# Configuration
# --------------------------------------------------

input_file = os.path.expanduser(
    "~/ML_projects/commoncrawl.warc.wet"
)

output_file = "internet_corpus.txt"

TARGET_SIZE = 50 * 1024 * 1024  # 50 MB

# --------------------------------------------------
# Text cleaning
# --------------------------------------------------

def clean_text(text):

    # Remove JavaScript
    text = re.sub(
        r"<script\b[^>]*>.*?</script>",
        " ",
        text,
        flags=re.IGNORECASE | re.DOTALL
    )

    # Remove CSS
    text = re.sub(
        r"<style\b[^>]*>.*?</style>",
        " ",
        text,
        flags=re.IGNORECASE | re.DOTALL
    )

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Decode HTML entities
    text = html.unescape(text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


# --------------------------------------------------
# Extract, clean and deduplicate
# --------------------------------------------------

def prepare_corpus():

    seen = set()
    total_bytes = 0
    documents = 0

    with open(input_file, "rb") as source, \
         open(output_file, "w", encoding="utf-8") as output:

        for record in ArchiveIterator(source):

            if record.rec_type != "conversion":
                continue

            raw_text = record.content_stream().read()

            text = raw_text.decode(
                "utf-8",
                errors="ignore"
            )

            # Deduplicate line by line
            for line in text.splitlines():

                line = clean_text(line)

                if len(line.split()) < 10:
                    continue

                if line in seen:
                    continue

                encoded = line + "\n"
                size = len(encoded.encode("utf-8"))

                if total_bytes + size > TARGET_SIZE:
                    break

                output.write(encoded)

                seen.add(line)
                total_bytes += size
                documents += 1

            if total_bytes >= TARGET_SIZE:
                break

    print(f"Unique lines: {documents}")
    print(f"Output size: {total_bytes / (1024**2):.2f} MB")
    print(f"Saved to: {output_file}")


if __name__ == "__main__":
    prepare_corpus()
