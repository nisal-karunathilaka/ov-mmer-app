.PHONY: setup app scrape download index pipeline catalog-10k help

setup:
	./run setup

app:
	./run app

scrape:
	./run scrape $(ARGS)

download:
	./run download $(ARGS)

index:
	./run index $(ARGS)

pipeline:
	./run pipeline $(ARGS)

catalog-10k:
	./run catalog-10k $(ARGS)

help:
	./run help
