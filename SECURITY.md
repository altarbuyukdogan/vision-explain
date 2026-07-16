# Security policy

Vision Explain processes images locally and collects no telemetry. The command-line interface only constructs explicitly supported torchvision architectures with official torchvision weight enums. It never loads a user-provided pickle-based PyTorch checkpoint; arbitrary `.pt` and `.pth` loading is intentionally out of scope because unsafe deserialization can execute code.

Official pretrained weights may be downloaded through PyTorch infrastructure on first use and then read from the local PyTorch cache. Input images, predictions, attribution maps, and report metadata are not uploaded by this project.

Image decoding is not risk-free. Vision Explain validates decoded formats and applies a 50-million-pixel default limit, but these controls do not eliminate vulnerabilities in Pillow or its underlying codecs. Keep dependencies current and avoid processing untrusted files in a privileged environment.

For a potentially sensitive vulnerability, contact `altarbdogan@me.com` privately with a description, reproduction steps, affected version, and impact. Please avoid opening a public issue until maintainers have had a reasonable opportunity to respond.
