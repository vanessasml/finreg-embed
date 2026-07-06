.PHONY: extract dataset train eval reindex all

extract:
	python -m finreg_embed.extract

dataset:
	python -m finreg_embed.build_dataset

train:
	python -m finreg_embed.train

eval:
	python -m finreg_embed.evaluate

reindex:
	python -m finreg_embed.reindex --require-eval

all: extract dataset train eval reindex
