# Sentence explorer and local API

![The explorer with a Luxembourgish example and six ranked matches](figures/explorer.png)

Install the optional web dependencies from a checkout. Running `letzembed serve` without a path selects the dictionary included in the installed wheel. Pass an explicit index path for any other trusted collection.

```sh
python -m pip install ".[web]"
letzembed serve embeddings/lod.safetensors
```

Open [the explorer](http://127.0.0.1:8765). This mode reads stored vectors and requires no base model. The row browser displays full sentences. Every process with access to the server can retrieve the entire index. Avoid sensitive collections on shared computers.

To enable new text, run `letzembed setup` once. Restart the server with `letzembed serve embeddings/lod.safetensors --encode`. The two text fields in Compare accept different languages. Scores measure cosine similarity, so high values can still occur for conflicting sentences.

## REST interface

| Endpoint | JSON input | Output |
| --- | --- | --- |
| GET /info | None | Row count, dimensions and encoder status |
| POST /search | `{"row":892,"k":3}` | Neighbors excluding the selected row |
| POST /search | `{"text":"Gudde Moien","k":3}` | Matches for a new query |
| POST /compare | `{"first":"Gudde Moien","second":"Good morning"}` | Cosine similarity |
| POST /encode | `{"text":"Gudde Moien"}` | 768 floats and an encoder fingerprint |

The last three calls require `--encode`. Send application/json with a content length up to 32 KiB. Each text accepts up to 2,048 characters and the encoder token limit applies. Set k from 1 to 25. For example, from a second terminal run

```sh
curl -sS -H 'Content-Type: application/json' -d '{"row":892,"k":3}' http://127.0.0.1:8765/search
```

## Docker

The image contains the small dictionary collection. The optional encoder can read a previously populated model cache mounted read-only at /models. Use a protected directory outside the checkout for the generated password file. The container runs as UID 10001, which must be able to read it. The example uses a temporary directory accessible only to the local user and mounts one readable file.

```sh
docker build -t letzembed .
secret_dir=$(mktemp -d)
openssl rand -hex 32 > "$secret_dir/password"
chmod 444 "$secret_dir/password"
docker run --rm -p 127.0.0.1:8765:8765 -v "$secret_dir/password:/run/secrets/letzembed:ro" letzembed
```

Sign in as `letzembed` using the file contents. Use a new secret per deployment. The container binds all interfaces internally and refuses to start without a password file. Publish only to loopback. Basic authentication over plain HTTP does not encrypt credentials. This service is intended for local use. It has no public deployment configuration.

For authenticated requests in a second shell, use the generated password when curl prompts. To enable the encoder in the container, stop the first container, run `letzembed setup` on the host and mount the verified cache. UID 10001 must have read access to the selected directory. Use a dedicated cache for this purpose.

```sh
curl -u letzembed http://127.0.0.1:8765/info
docker run --rm -p 127.0.0.1:8765:8765 \
  -v "$secret_dir/password:/run/secrets/letzembed:ro" \
  -v "${LETZEMBED_HOME:-$HOME/.cache/letzembed}:/models:ro" letzembed --encode
```
