# Example images

The example photographs in this directory were provided to the project as public-domain images. They may be used to try Vision Explain locally and to demonstrate its generated reports.

| File | Description | Dimensions | License and attribution |
| --- | --- | ---: | --- |
| `dog.jpg` | Dog photograph | 615 × 599 | Public domain; no attribution required. Original source URL was not recorded. |
| `cat.jpg` | Cat photograph | 1280 × 853 | Public domain; no attribution required. Original source URL was not recorded. |

The public-domain designation above is based on the provenance supplied by the contributor who added the files. If the original source pages become available, add their URLs and any more specific public-domain statements here so the provenance remains independently verifiable.

These images are demonstration inputs only. They are not part of the automated test suite, and the repository does not claim that they were absent from any model's training data.

Example usage:

```bash
vision-explain analyze \
  --model resnet18 \
  --image examples/images/dog.jpg \
  --output-dir outputs/dog
```
