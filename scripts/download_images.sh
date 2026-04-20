#!/bin/bash
################################################################################
# download_images.sh - Download test images from USC-SIPI Image Database
#
# Downloads grayscale images from the Miscellaneous volume of the SIPI database.
# Images are saved as PNG in data/input/ for processing by the pipeline.
#
# Source: https://sipi.usc.edu/database/database.php?volume=misc
################################################################################

set -e

INPUT_DIR="data/input"
mkdir -p "$INPUT_DIR"

echo "Downloading images from USC-SIPI Image Database..."
echo "Source: https://sipi.usc.edu/database/database.php?volume=misc"
echo ""

# USC-SIPI Miscellaneous volume images
# Format: TIFF, 8-bit grayscale or 24-bit color
IMAGES=(
    "4.1.01"   # House (256x256)
    "4.1.02"   # Couple (256x256)
    "4.1.05"   # Clock (256x256)
    "4.2.01"   # Splash / Lena (512x512)
    "4.2.03"   # Baboon / Mandrill (512x512)
    "4.2.04"   # Girl / Barbara (512x512)
    "5.1.09"   # Moon surface (256x256)
    "5.2.08"   # Aerial (512x512)
)

BASE_URL="https://sipi.usc.edu/database/misc"

download_count=0

for img in "${IMAGES[@]}"; do
    tiff_file="${INPUT_DIR}/${img}.tiff"
    png_file="${INPUT_DIR}/${img}.png"
    
    # Skip if already downloaded
    if [ -f "$png_file" ]; then
        echo "  [SKIP] ${img}.png already exists"
        download_count=$((download_count + 1))
        continue
    fi
    
    echo "  [DOWNLOAD] ${img}.tiff ..."
    
    # Download TIFF from SIPI
    if wget -q -O "$tiff_file" "${BASE_URL}/${img}.tiff" 2>/dev/null; then
        # Convert to grayscale PNG using ImageMagick
        if command -v convert &> /dev/null; then
            convert "$tiff_file" -colorspace Gray -depth 8 "$png_file"
            rm -f "$tiff_file"
            echo "  [OK] Converted to ${img}.png"
        elif command -v ffmpeg &> /dev/null; then
            # Fallback: use ffmpeg for conversion
            ffmpeg -y -i "$tiff_file" -pix_fmt gray "$png_file" 2>/dev/null
            rm -f "$tiff_file"
            echo "  [OK] Converted to ${img}.png (via ffmpeg)"
        else
            echo "  [WARN] No image converter found. Keeping TIFF format."
            echo "         Install ImageMagick: sudo apt install imagemagick"
        fi
        download_count=$((download_count + 1))
    else
        echo "  [ERROR] Failed to download ${img}.tiff"
    fi
done

echo ""
echo "Download complete: ${download_count}/${#IMAGES[@]} images"
echo "Images saved to: ${INPUT_DIR}/"
echo ""

# List downloaded files
ls -la "$INPUT_DIR"/ 2>/dev/null || true
