"""The term machinery extraction shares with normalization.

    abbreviations every paper's own definitions, mined once into a store
    labels        do two labels name one thing -- which tokens carry identity, and how
                  two forms of a clinical noun are made to collide
    folding       case, punctuation, accents and plurals -- the orthography all of them share

The extraction corpus builds the abbreviation store and the repairs read it. The fetched
vocabularies (ONVOC, MONDO), `phrases` and the release fetcher moved to
neurostuff/atlas-workflow with the normalizers that link values against them; they import
these three from here.

The direction is one way: `abbreviations` -> `labels` -> `folding`. This package imports
`paths` and nothing else. Everything else may import it.
"""
