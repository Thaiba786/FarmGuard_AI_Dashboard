# scripts/download_audio_youtube.py
import os
import ssl
import time
import requests
import certifi
import yt_dlp

# -- CONFIG
API_KEY = "AIzaSyAqbooVEuDusC01bdVEtWNZCq0thIKwW_Y"   # your API key
CLASSES = ['buffalo','pig','lion','tiger','wild_boar','elephant','deer','nilgai','monkey']
OUT_ROOT = "data/audio/raw"
os.makedirs(OUT_ROOT, exist_ok=True)

# Ensure Python/openssl uses certifi bundle where possible
os.environ['SSL_CERT_FILE'] = certifi.where()

def get_video_urls(query, max_results=5):
    """Use YouTube Data API v3 (via requests). Tries certifi bundle first, falls back to verify=False if needed."""
    search_url = (
        "https://www.googleapis.com/youtube/v3/search"
        f"?part=snippet&type=video&q={requests.utils.requote_uri(query)}"
        f"&maxResults={max_results}&key={API_KEY}"
    )
    try:
        # safe: explicitly verify with certifi bundle
        r = requests.get(search_url, timeout=15, verify=certifi.where())
        r.raise_for_status()
    except requests.exceptions.SSLError as e:
        # insecure fallback (only if necessary)
        print("⚠️ SSL verification failed for requests; retrying WITHOUT verification (insecure).")
        r = requests.get(search_url, timeout=15, verify=False)
    rj = r.json()
    if 'error' in rj:
        raise Exception(rj['error'].get('message', rj['error']))
    items = rj.get('items', [])
    urls = []
    for it in items:
        vid = it.get('id', {}).get('videoId')
        if vid:
            urls.append(f"https://www.youtube.com/watch?v={vid}")
    return urls

def download_audio_from_urls(urls, out_dir):
    """Download list of YouTube urls to WAV using yt-dlp.
    Tries with certificate verification; if that fails, retries with nocheckcertificate=True (insecure).
    """
    # Use certifi bundle for child processes
    os.environ['SSL_CERT_FILE'] = certifi.where()

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": os.path.join(out_dir, "%(title)s.%(ext)s"),
        "noplaylist": True,
        "quiet": False,
        "http_headers": {
            # mimic a regular browser UA to reduce 403s
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                          "(KHTML, like Gecko) Chrome/121.0 Safari/537.36"
        },
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "wav",
            "preferredquality": "192",
        }],
        # start with verification ON
        "nocheckcertificate": False,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download(urls)
    except Exception as e:
        msg = str(e).lower()
        if "certificate" in msg or "ssl" in msg or "ssl: certificate" in msg:
            # retry insecurely (last resort)
            print("⚠️ yt-dlp failed with SSL certificate error. Retrying with nocheckcertificate=True (insecure).")
            ydl_opts["nocheckcertificate"] = True
            # OPTIONAL: set "no_warnings": True anywhere if you want quieter output
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download(urls)
        else:
            # re-raise for other errors (403, network, etc.)
            raise

def download_audio(animal, max_videos=5):
    out_dir = os.path.join(OUT_ROOT, animal)
    os.makedirs(out_dir, exist_ok=True)
    query = f"{animal} animal sound"
    print(f"\n🔊 Searching YouTube for: {query} (max {max_videos})")
    urls = []
    try:
        urls = get_video_urls(query, max_videos)
    except Exception as e:
        print(f"❌ YouTube Data API search failed for {animal}: {e}")
        # we can optionally return here
        return

    if not urls:
        print(f"⚠️ No results found for {animal}")
        return

    print(f"Found {len(urls)} videos for {animal}, downloading...")
    try:
        download_audio_from_urls(urls, out_dir)
        print(f"✅ Finished downloading {animal}")
    except Exception as e:
        print(f"❌ Error downloading {animal}: {e}")

if __name__ == "__main__":
    # iterate classes
    for cls in CLASSES:
        download_audio(cls, max_videos=3)   # reduce to 2-3 per class for quick demo
        time.sleep(1)
