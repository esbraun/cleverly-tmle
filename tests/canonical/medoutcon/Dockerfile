# The medoutcon comparator of mediation-static (plan X5 5.5), a declared placeholder.
#
# medoutcon is pinned at commit 307b576790e52c70d05fef8af00e9a88a2147e06 (plan X5, "Comparators,
# pinned as decided").  The comparator change, which runs in a later local phase, adds the
# archive's sha256 and the package dependencies, builds this image and replaces the runner.
# Until then the comparator is pending: the study driver starts no container and the manifest
# records these bytes as the declared reference sources.
FROM rocker/r-ver:4.5.2@sha256:fd4ccdd3a4a6f7ef805e2daeee2a0fe3bf126bc231f36351223baecf5a595a4c

RUN Rscript -e "download.file('https://github.com/nhejazi/medoutcon/archive/307b576790e52c70d05fef8af00e9a88a2147e06.tar.gz', '/tmp/medoutcon.tar.gz', mode = 'wb')" \
    && R CMD INSTALL /tmp/medoutcon.tar.gz \
    && rm /tmp/medoutcon.tar.gz

WORKDIR /work
ENTRYPOINT ["Rscript"]
