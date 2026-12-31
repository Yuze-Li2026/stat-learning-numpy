# Dataset provenance and redistribution

The project's MIT license applies to its own code and documentation, not to third-party datasets or textbook content. Cached files are preserved here pending individual rights verification. A cache checksum confirms byte identity with the audited repository, not authenticity from upstream.

| Cached file | Source and status |
| --- | --- |
| iris/iris.data | [UCI Iris](https://archive.ics.uci.edu/dataset/53/iris), R. A. Fisher, DOI 10.24432/C56C76. UCI lists CC BY 4.0; attribution is required. |
| skimage/astronaut.png | [scikit-image astronaut](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut), NASA photograph of Eileen Collins, public-domain status stated in upstream documentation. |
| 20news/20news-bydate.tar.gz | [20 Newsgroups](http://qwone.com/~jason/20Newsgroups/), Jason Rennie. By-date archive from the linked distribution. The [UCI archive](https://kdd.ics.uci.edu/databases/20newsgroups/20newsgroups.data.html) permits attributed educational use, but this does not establish rights over this exact variant or individual messages. The underlying messages may have third-party rights; blanket redistribution rights not verified. |
| karate/karate.zip | Zachary's Karate Club network; W. W. Zachary, 1977, from [Newman network data](http://www-personal.umich.edu/~mejn/netdata/). Exact archive distribution license not independently verified. |

Before further redistribution of uncertain caches, verify source and rights; prefer source-linked acquisition if the terms are unclear. No statement here grants a new license to a third-party file.

Verify the cached files from the repository root (Linux/macOS with GNU coreutils):

    sha256sum -c data/SHA256SUMS
