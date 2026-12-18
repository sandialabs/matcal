# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.

copyright = ('2025 National Technology & Engineering Solutions of Sandia, '+
    'LLC (NTESS). Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government '+
    'retains certain rights in this software')


import sys
import os
import inspect
import shutil
from glob import glob


sys.path.insert(0, os.path.abspath("../../"))
from matcal.version import __version__

site_docs_path = os.path.join("..", "..", "..", "site_matcal", "documentation")
# ``pretrained_surrogates.rst`` is surfaced under the "Pre-trained Surrogates"
# section of Surrogates.rst (via pretrained_surrogates_includes.rst below), so it
# must NOT also be added to the top-level site toctree; otherwise it would appear
# both in the main table of contents and under the Surrogates page.
_site_toctree_exclude = {"pretrained_surrogates"}
rsts_to_include = []
if os.path.exists(site_docs_path):
    for filename in glob(os.path.join(site_docs_path, "*.rst")):
        shutil.copyfile(filename, os.path.join(os.getcwd(), os.path.basename(filename)))
        rst_name = os.path.splitext(os.path.basename(filename))[0]
        if rst_name in _site_toctree_exclude:
            continue
        rsts_to_include.append(rst_name)


def _copy_hidden_site_sections(docs_path: str) -> list[str]:
    """
    Copy each subdirectory of the site documentation that has an
    ``index.rst`` (its ``.rst`` files, recursively) into the build.

    :param docs_path: the site documentation directory.
    :return: the ``<subdirectory>/index`` documents, for a hidden toctree.
    """
    sections = []
    for entry in sorted(os.listdir(docs_path)):
        section_path = os.path.join(docs_path, entry)
        if not os.path.isfile(os.path.join(section_path, "index.rst")):
            continue
        for root, _, files in os.walk(section_path):
            for name in files:
                if not name.endswith(".rst"):
                    continue
                target = os.path.relpath(os.path.join(root, name), docs_path)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                shutil.copyfile(os.path.join(root, name), target)
        sections.append(f"{entry}/index")
    return sections


# Site subdirectories with an index.rst are hidden sections: their pages build
# and link to each other, but are not shown in the navigation.
hidden_site_sections = []
if os.path.exists(site_docs_path):
    hidden_site_sections = _copy_hidden_site_sections(site_docs_path)
with open("site_includes.rst", 'w') as f:
    if rsts_to_include:
        f.write('.. toctree::\n\t:maxdepth: 3\n\n')
        for rst in rsts_to_include:
            f.write(f'\t{rst}\n')
    if hidden_site_sections:
        f.write('\n.. toctree::\n\t:hidden:\n\n')
        f.writelines(f'\t{section}\n' for section in hidden_site_sections)
    
# Pre-trained (site-specific) surrogate documentation. The "Pre-trained
# Surrogates" section of Surrogates.rst includes the generated file below. When
# the site_matcal pre-trained surrogate artifacts are present, we emit the
# descriptive content; otherwise the include is left empty so the section does
# not appear in a standalone (non-site) build.
_pretrained_surrogate_dir = os.path.join(
    "..", "..", "..", "site_matcal", "sandia", "pretrained_surrogates",
    "hosford_aluminum")
_pretrained_surrogate_doc = os.path.join(
    "..", "..", "..", "site_matcal", "documentation",
    "pretrained_surrogates.rst")
_have_pretrained_surrogates = (
    os.path.exists(os.path.join(_pretrained_surrogate_dir, "uniaxial_tension",
                                "aluminum_hosford_tension_sg_surrogate.joblib"))
    or os.path.exists(os.path.join(_pretrained_surrogate_dir, "top_hat_shear",
                                   "aluminum_hosford_top_hat_shear_sg_surrogate.joblib"))
    or os.path.exists(_pretrained_surrogate_doc))
with open("pretrained_surrogates_includes.rst", "w") as f:
    if _have_pretrained_surrogates and os.path.exists(_pretrained_surrogate_doc):
        shutil.copyfile(_pretrained_surrogate_doc,
                        os.path.join(os.getcwd(), "pretrained_surrogates.rst"))
        f.write(".. include:: pretrained_surrogates.rst\n")

# Make site_matcal importable for autodoc when it is available, so the
# pre-trained surrogate classes and their methods can be documented and
# cross-referenced. The parent of site_matcal (the repository root) is added to
# sys.path. This is a no-op for a standalone (non-site) build.
_site_matcal_parent = os.path.abspath(os.path.join("..", "..", ".."))
if _have_pretrained_surrogates and os.path.isdir(
        os.path.join(_site_matcal_parent, "site_matcal")):
    sys.path.insert(0, _site_matcal_parent)

# API reference for the site-specific pre-trained surrogate model classes. This
# is included from "User API Documentation.rst" and is only populated when
# site_matcal is available, so a standalone (non-site) build is unaffected.
_pretrained_api_module = (
    "site_matcal.sandia.pretrained_surrogates.hosford_aluminum.surrogate_models")
_pretrained_api_classes = [
    "HosfordAluminumTensionSurrogateModel",
    "HosfordAluminumTopHatShearSurrogateModel",
]
with open("pretrained_surrogates_api_includes.rst", "w") as f:
    if _have_pretrained_surrogates and os.path.isdir(
            os.path.join(_site_matcal_parent, "site_matcal")):
        f.write("Pre-trained Surrogates (site_matcal)\n")
        f.write("====================================\n\n")
        for class_name in _pretrained_api_classes:
            f.write(f".. autoclass:: {_pretrained_api_module}.{class_name}\n")
            f.write("   :members: use_imperial_units, use_SI_units, "
                    "unit_system, parameter_bounds, surrogate\n")
            f.write("   :show-inheritance:\n\n")

# Site-specific sphinx-gallery examples for the pre-trained surrogates. These
# only exist when site_matcal is available; the gallery directory is added to
# the sphinx_gallery_conf below only when the example scripts are present so a
# standalone (non-site) build is unaffected.
_pretrained_surrogate_examples_src = os.path.join(
    "..", "..", "..", "site_matcal", "documentation",
    "pretrained_surrogate_examples")
_build_pretrained_surrogate_gallery = (
    _have_pretrained_surrogates
    and os.path.exists(os.path.join(_pretrained_surrogate_examples_src,
                                    "README.rst")))
# -- Project information -----------------------------------------------------

project = 'MatCal Users Guide'
author = 'Kyle Karlson, Matthew Kury, Reese Jones'

# The full version, including alpha/beta/rc tags
release = __version__
nitpicky = True
nitpick_ignore = [('py:class', "matcal.core.pruner.DirectoryPrunerBase"),
                ('py:class', "matcal.core.objective.MetricFunctionBase"),
                ('py:class', "TextIOWrapper"), 
                # Classes named in type hints whose modules are not in the
                # API documentation.
                ("py:class", "matcal.dakota.gradient_convergence.ConvergenceSettings"),
                ("py:class", "matcal.full_field.TwoDimensionalFieldGrid.MeshSkeleton"),
                ("py:meth", "os.path.split")]
nitpick_ignore_regex = [('py:exc', ".*Err.*"), 
                        ('py:class', '.*HWD.*SurfaceExtractor'), 
                        ('py:class', 'numpy.*typ.*')]

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx_gallery.gen_gallery',
    'sphinx_copybutton',
    'sphinxcontrib.bibtex',
    'sphinx.ext.intersphinx',
    'sphinx.ext.coverage',
    'sphinx.ext.todo',
    'sphinx.ext.viewcode',
    'sphinx.ext.imgmath',
    'sphinx.ext.autosectionlabel',
    'matplotlib.sphinxext.plot_directive']

# Prefix section labels with their document (``:ref:`doc:Title```), so
# repeated headings such as "Theory" in different documents do not collide.
autosectionlabel_prefix_document = True

# Figures drawn by ``.. plot::`` blocks: show the figure, not its source code.
plot_include_source = False
plot_html_show_source_link = False
plot_html_show_formats = False

autosummary_generate = True
numfig = True
# Document both class doc strings and the __init__ function doc strings
autoclass_content = 'both'

# list of members to document.
autodoc_default_options = {
    'members': True,
    'noindex': True,
    'member-order': 'bysource',
    'exclude-members': 'Exception',
    'inherited-members': True,
    'private-members': False
}

sphinx_gallery_conf = {
    'examples_dirs': ['../introduction_examples',
                      '../advanced_examples',
                      '../matcal_model_v_and_v', 
                      '../full_field_verification_examples',
                      '../full_field_study_verification_examples',
                      '../surrogate_examples',
                      '../surrogate_verification',
                      '../uq_verification_examples',
                      '../uq_validation_examples',
                      ],
    # '../solid_mechanics_steel'],   # path to your example scripts

    'gallery_dirs': ['introduction_examples',
                     'advanced_examples',
                     'matcal_model_v_and_v', 
                     'full_field_verification_examples',
                     'full_field_study_verification_examples', 
                     'surrogate_examples',
                     'surrogate_verification',
                     'uq_verification_examples',
                     'uq_validation_examples',
                     ],
    # 'solid_mechanics_steel'],  # path to where to save gallery generated out
    'within_subsection_order': "FileNameSortKey",
    'nested_sections': False,
#    'filename_pattern': '/plot_6061',
}

# Append the site-specific pre-trained surrogate example gallery when present.
if _build_pretrained_surrogate_gallery:
    sphinx_gallery_conf['examples_dirs'].append(_pretrained_surrogate_examples_src)
    sphinx_gallery_conf['gallery_dirs'].append('pretrained_surrogate_examples')


# way to exclude exceptions
def autodoc_skip_filter(app, what, name, obj, skip, options):
    exclude = skip
    filters = []
    filters += [autodoc_skip_exceptions, autodoc_skip_private_functions_classes,
                 autodoc_skip_nonmatcal_objects, 
                 autodoc_skip_explicit_class_patterns,
                 autodoc_skip_undocumented_functions_classes]
    for current_filter in filters:
        exclude = exclude or current_filter(app, what, name, obj, skip, options)
        if exclude:
            break
    autodoc_probe(app, what, name, obj, skip, options, exclude)
    return exclude


def autodoc_skip_exceptions(app, what, name, obj, skip, options):
    exclusions = ('exception')

    exclude = what in exclusions
    try:
        exclude = exclude or issubclass(obj, Exception)
        if exclude:
            print(f"Skipping: {name} --- Exception")
    except:
        pass

    return skip or exclude


def autodoc_skip_private_functions_classes(app, what, name, obj, skip, options):
    exclude = False
    if (what == "function" or what == "class") and name[0] == "_":
        exclude = True
        print(f"Skipping: {name} --- Private Function")
    return exclude or skip


def _is_function_like(what):
    return what not in ["module", "exception"]


def autodoc_skip_nonmatcal_objects(app, what, name, obj, skip, options):
    exclude = False
    if _is_function_like(what):
        try:
            source_file = inspect.getfile(obj)
        except TypeError:
            source_file = ""
        source_file = source_file.split("/")
        # property methods in classes are wrapped as a seperate class known as a property
        # This means that when using a file path to see if the object has a matcal path
        # we need to exclude the properties
        if ('matcal' not in source_file) and not isinstance(obj, property):
            exclude = True
            print(f"Skipping: {name} --- Not MatCal")
    return skip or exclude


def autodoc_skip_undocumented_functions_classes(app, what, name, obj, skip,
                                                options):
    """Skip functions and classes without a docstring.

    autodoc already leaves these out of the module pages; this also keeps
    them out of the autosummary tables, whose entries would otherwise link
    to nothing.
    """
    is_function_or_class = inspect.isfunction(obj) or inspect.isclass(obj)
    return skip or (is_function_or_class and not inspect.getdoc(obj))


def _is_class(what):
    return what == "class"


# Users create Bayesian calibration studies only through the
# DramBayesianCalibrationStudy factory function, so the classes it returns
# and the adaptive Metropolis study are not documented.
_UNDOCUMENTED_CLASSES = ["AdaptiveMetropolisBayesianCalibrationStudy",
                         "QuesoDramBayesianCalibrationStudy",
                         "MuqDramBayesianCalibrationStudy"]


def autodoc_skip_explicit_class_patterns(app, what, name, obj, skip, options):
    skip_list = ["CollectionBase", "Mock", "mock", "Base"]
    exclude = name.split(".")[-1] in _UNDOCUMENTED_CLASSES
    if _is_class(what):
        for skip_pattern in skip_list:
            if (skip_pattern in name and "StudyBase" not in name and
                "DataConditionerBase" not in name):
                exclude = True
                #print(f"Skipping Class: {name} --- Fit pattern: {skip_pattern}")
                break
    return exclude or skip


def autodoc_probe(app, what, name, obj, skip, options, exclude):
    is_on = True
    if is_on:
        if _is_function_like(what):
            pass
            #print(what)
            #print(name)
            #print(obj)
            #print(f"skip: {skip}")
            #print(f"exclude: {exclude}")
            #print(options)
            #print("------")
    return skip


def setup(app):
    # it appears you can only add one
    app.connect('autodoc-skip-member', autodoc_skip_filter)


# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates', ]

# The master toctree document.
#master_doc = 'matcal_user_documentation'

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ['_build', 'full_field_verification_examples/index.rst', 
                    'matcal_model_v_and_v/index.rst', 
                    'full_field_study_verification_examples/index.rst',
                    'advanced_examples/user_model_studies/index.rst',
                    'introduction_examples/sierra_material_point_examples/index.rst',
                    'surrogate_verification/index.rst']


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = 'sphinx_rtd_theme'

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a filenamed "default.css" will overwrite the builtin "default.css".
html_static_path = ['_static']
html_css_files = ['custom.css']  # allows any width to text instead of default limit


latex_elements = {
    'preamble': "\\usepackage{amsmath}\n"
}
imgmath_image_format = 'svg'

try:
    imgmath_latex_preamble  # check whether this is already defined
except NameError:
    imgmath_latex_preamble = ""

with open("latex_macros.sty", "r") as f:
    for macro in f.readlines():
        # used when building latex and pdf versions
        latex_elements['preamble'] += macro
        # used when building html version
        imgmath_latex_preamble += macro

# -- Extension configuration -------------------------------------------------

# -- Options for intersphinx extension ---------------------------------------

# Example configuration for intersphinx: refer to the Python standard library.


intersphinx_mapping = {"python": ('https://docs.python.org/3', None),
        "numpy":('https://numpy.org/doc/stable/', None), 
        "matplotlib":('https://matplotlib.org/stable/', None)}

# -- Options for todo extension ----------------------------------------------

# If true, `todo` and `todoList` produce output, else they produce nothing.
todo_include_todos = True


##Bibtext files for references###
bibtex_bibfiles = ['refs.bib']
bibtex_default_style = 'plain'




html_theme_options = {
    # Toc options
    'collapse_navigation': False,
    'sticky_navigation': True,
    'navigation_depth': 4,
    'includehidden': True,
    'titles_only': False,
}
