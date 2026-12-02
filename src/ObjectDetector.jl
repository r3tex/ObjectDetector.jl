module ObjectDetector
export YOLO
export prepare_image, prepare_image!, resizekern, sizethatfits, emptybatch, draw_boxes
export train!, save_weights, TrainSample, load_darknet_dataset, load_darknet_labels

import Flux.gpu

using ImageFiltering
using ImageTransformations
using ImageCore

using ImageDraw
using PrecompileTools
using TimerOutputs
using AllocArrays
using Adapt
using Cairo
using Colors

const to = TimerOutput()

"""
    benchmark(; models = sort(collect(keys(YOLO.YOLO_MODELS))), kw...)

Benchmark the pretrained models. Requires BenchmarkTools and PrettyTables to
be loaded first: `using BenchmarkTools, PrettyTables`.
"""
function benchmark end

"""
    metal(model; precision = Float16)

Run a YOLO model's convolutional trunk on the Apple GPU as one compiled MPSGraph,
keeping image preparation and post-processing on the CPU. Pass a model built for the
CPU (the default unless a GPU package is loaded with `use_gpu = true`). Requires
Metal.jl to be loaded first: `using Metal`.

`precision = Float16` is roughly twice as fast as `Float32`, at the cost of small
differences in confidence scores. Models with batch-norm layers that were kept
trainable, and YOLOv2 models, are not supported.

The returned model shares its buffers with `model`, so don't run both at once. Calls on
the returned model from several tasks are safe but run one at a time.
"""
function metal end

function __init__()
    Base.Experimental.register_error_hint(MethodError) do io, exc, argtypes, kwargs
        if exc.f === benchmark
            print(io, "\nObjectDetector.benchmark requires BenchmarkTools and PrettyTables: run `using BenchmarkTools, PrettyTables` first.")
        elseif exc.f === metal && Base.get_extension(@__MODULE__, :MetalExt) === nothing
            print(io, "\nObjectDetector.metal requires Metal.jl: run `using Metal` first.")
        end
    end
end

abstract type AbstractModel end
function get_input_size end

include("prepareimage.jl")
include("allocators.jl")
include("training_data.jl")
include("eval.jl")

function uses_gpu end
function get_cfg end
function train! end
function save_weights end
# Not exported: `backbone` clashes with Metalhead.jl, which exports it for the
# same concept, and `evaluate` is too generic a name to claim.
function backbone end
function copy_backbone! end

## YOLO models
include(joinpath(@__DIR__,"yolo","yolo.jl"))
import .YOLO

include("utils.jl")

@setup_workload begin
    @compile_workload begin
        # A dummy-weight model needs no downloads and exercises cfg parsing,
        # chain construction, and the full inference + NMS path
        model = YOLO.Yolo(joinpath(YOLO.models_dir(), "yolov3-tiny.cfg"), nothing, 1;
                          silent=true, cfgchanges=[(:net, 1, :width, 160), (:net, 1, :height, 160)])
        batch = emptybatch(model)
        model(batch; detect_thresh=0.0, overlap_thresh=0.5)
        model(batch; detect_thresh=0.5, overlap_thresh=0.5)
    end
end

end #module
