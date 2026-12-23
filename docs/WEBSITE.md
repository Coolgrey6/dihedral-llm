# Hosting the static site

The `website/` folder is plain HTML, CSS, and JavaScript. No build step.

## Local preview

```bash
python3 -m http.server 8080 --directory website
```

## dihedralcore.com

Copy the contents of `website/` to either:

- `https://www.dihedralcore.com/e8-lm/`
- or a subdomain such as `https://e8lm.dihedralcore.com/`

If you host it as a subdirectory, keep the relative links (`css/style.css`, `architecture.html`) intact.

After a Hugging Face Space exists, replace the placeholder URL in `demo.html`.
