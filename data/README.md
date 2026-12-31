# Dataset provenance and redistribution

The project's MIT license applies to its original code and documentation, not to third-party datasets or textbook content.

| Included dataset | Source and status |
| --- | --- |
| iris/iris.data | R. A. Fisher, Iris, UCI Machine Learning Repository, DOI [10.24432/C56C76](https://doi.org/10.24432/C56C76). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); no content transformation, canonical LF line endings. |
| skimage/astronaut.png | [scikit-image astronaut](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut), NASA photograph of Eileen Collins; upstream states public domain. |
| Generated in common/synthetic.py | Original synthetic topic-token corpus and 12-node artificial graph. Deterministic, no real messages, author names, email addresses, or social-network members. |

The previously bundled 20 Newsgroups and Karate Club archives are removed from the current tree because redistribution permissions were not verified for those exact archives. Real posts can contain personal information; the default demos no longer download, parse or use these archives. No history rewrite has been performed. Old Git objects or clones may still contain them. Consult the original source only if independently permitted to use the relevant data. The synthetic examples illustrate algorithm behavior and are not external benchmark results.

Verify included cached files from the root:

    sha256sum -c data/SHA256SUMS
