import requests

url = "http://127.0.0.1:8000/predict"

with open("p.png", "rb") as image_file:
    files = {
        "file": (
            "p.png",
            image_file,
            "image/png",
        )
    }
    response = requests.post(
        url,
        files=files,
        timeout=30,
    )
print("Status code:", response.status_code)
print("Response:", response.json())
