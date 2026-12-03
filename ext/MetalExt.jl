module MetalExt

using Metal
using Metal: MTL
using Metal.MPS: MPSShape, MPSCommandBuffer, encode!
using Metal.MPSGraphs: MPSGraph, MPSGraphTensor, MPSGraphTensorData, placeholderTensor,
    castTensor, additionWithPrimaryTensor, multiplicationWithPrimaryTensor,
    maximumWithPrimaryTensor, constantWithScalar, exponentWithTensor, logarithmWithTensor,
    negativeWithTensor, convolution2DWithSourceTensor, MPSGraphConvolution2DOpDescriptor,
    reshapeTensor, broadcastTensor, maxPooling2DWithSourceTensor,
    MPSGraphPooling2DOpDescriptor, mps_axis, MPSGraphExecutionDescriptor,
    MPSGraphCompilationDescriptor, MPSGraphOptimizationLevel0
using Metal.ObjectiveC: @objc, id, nil
using Metal.ObjectiveC.Foundation: NSArray, NSDictionary, NSString, NSInteger, NSUInteger
import Flux
import ObjectDetector
import ObjectDetector: AbstractModel, emptybatch, prepare_image, uses_gpu, get_cfg,
    get_input_size, draw_boxes, draw_boxes!, AllocWrappedModel
using ObjectDetector.YOLO: Yolo, infer

struct MetalYolo{T} <: AbstractModel
    yolo::Yolo
    graph::MPSGraph
    feeds::NSDictionary
    results::NSDictionary
    desc::MPSGraphExecutionDescriptor
    input::MtlArray{Float32,4,Metal.SharedStorage}
    heads::Vector{MtlArray{Float32,4,Metal.SharedStorage}}
    weights::Vector{MtlArray{T,4}}  # read by the graph on every run
    # MPSGraph keeps resources per command queue, so each task's default queue would
    # allocate its own set and never free it.
    queue::MTL.MTLCommandQueue
    lock::ReentrantLock
end

function Base.show(io::IO, m::MetalYolo{T}) where {T}
    print(io, "MetalYolo{$T}(", m.yolo.cfg[:cfgname], ", batch ", m.yolo.cfg[:batchsize], ")")
end

ObjectDetector.metal(m::AllocWrappedModel; kw...) = ObjectDetector.metal(m.model; kw...)
function ObjectDetector.metal(yolo::Yolo; precision::Type{T} = Float16) where {T}
    T in (Float16, Float32) || throw(ArgumentError("precision must be Float16 or Float32"))
    Metal.functional() || error("Metal is not functional on this system")
    uses_gpu(yolo) && throw(ArgumentError("pass a CPU model: build it with `use_gpu = false`"))
    any(l -> l isa Flux.BatchNorm, Flux.modules(yolo.chain)) && throw(ArgumentError(
        "models with trainable batch norm are not supported; save and reload the weights without `trainable_batchnorm` first"))
    graph, xin, heads, consts, headsizes = build_graph(yolo, T)

    input = MtlArray{Float32,4,Metal.SharedStorage}(undef, size(emptybatch(yolo)))
    outs = [MtlArray{Float32,4,Metal.SharedStorage}(undef, s) for s in headsizes]
    for (o, out) in zip(outs, yolo.out)
        size(o) == size(yolo.W[out[:idx]]) ||
            error("graph head $(size(o)) does not match the model output $(size(yolo.W[out[:idx]]))")
    end
    # Every buffer is fixed, so the feeds and results are bound once, not on each run.
    feeds = NSDictionary(Dict{MPSGraphTensor,MPSGraphTensorData}(
        [xin => MPSGraphTensorData(input); [p => MPSGraphTensorData(a) for (p, a) in consts]]))
    results = NSDictionary(Dict{MPSGraphTensor,MPSGraphTensorData}(
        h => MPSGraphTensorData(o) for (h, o) in zip(heads, outs)))
    return MetalYolo{T}(yolo, graph, feeds, results, execution_descriptor(), input, outs, last.(consts),
        MTL.MTLCommandQueue(Metal.device()), ReentrantLock())
end

# Level 1 may move FP16 work to the Neural Engine, which was not faster for YOLO and
# which Metal.jl avoids because of hangs on large operations.
function execution_descriptor()
    cd = MPSGraphCompilationDescriptor()
    cd.optimizationLevel = MPSGraphOptimizationLevel0
    ed = MPSGraphExecutionDescriptor()
    ed.compilationDescriptor = cd
    return ed
end

function (m::MetalYolo)(img::AbstractArray; kw...)
    size(img) == size(m.input) ||
        throw(DimensionMismatch("expected a batch of size $(size(m.input)), got $(size(img))"))
    # The input, head and post-processing buffers are shared between calls.
    return @lock m.lock infer((yolo, img) -> forward!(m, img), m.yolo, img; kw...)
end

# Runs the graph and leaves the raw head outputs in the CPU model's output buffers.
function forward!(m::MetalYolo, img)
    copyto!(unsafe_wrap(Array, m.input), img)
    cmdbuf = MPSCommandBuffer(m.queue)
    encode!(cmdbuf, m.graph, m.feeds, m.results, nil, m.desc)
    cb = cmdbuf.commandBuffer
    MTL.commit!(cmdbuf)
    MTL.wait_completed(cb)
    for (h, out) in zip(m.heads, m.yolo.out)
        copyto!(m.yolo.W[out[:idx]], unsafe_wrap(Array, h))
    end
end

emptybatch(m::MetalYolo) = emptybatch(m.yolo)
prepare_image(img::AbstractArray, m::MetalYolo) = prepare_image(img, m.yolo)
uses_gpu(::MetalYolo) = false
get_cfg(m::MetalYolo) = get_cfg(m.yolo)
get_input_size(m::MetalYolo) = get_input_size(m.yolo)
draw_boxes(img, m::MetalYolo, padding, results; kw...) = draw_boxes(img, m.yolo, padding, results; kw...)
draw_boxes!(img::AbstractArray, m::MetalYolo, padding::AbstractArray, results; kw...) =
    draw_boxes!(img, m.yolo, padding, results; kw...)

## Graph construction

mpsshape(sz) = convert(MPSShape, reverse(collect(sz)))

function concat(g, ts, dim)
    @objc [g::id{MPSGraph} concatTensors:NSArray(ts)::id{NSArray}
                               dimension:dim::NSInteger
                                    name:"concat"::id{NSString}]::MPSGraphTensor
end
function slice(g, t, dim, start, len)
    @objc [g::id{MPSGraph} sliceTensor:t::id{MPSGraphTensor}
                             dimension:dim::NSUInteger
                                 start:start::NSInteger
                                length:len::NSInteger
                                  name:"slice"::id{NSString}]::MPSGraphTensor
end
function mps_sigmoid(g, t)
    @objc [g::id{MPSGraph} sigmoidWithTensor:t::id{MPSGraphTensor}
                                        name:"sigmoid"::id{NSString}]::MPSGraphTensor
end
function mps_tanh(g, t)
    @objc [g::id{MPSGraph} tanhWithTensor:t::id{MPSGraphTensor}
                                     name:"tanh"::id{NSString}]::MPSGraphTensor
end
function absolute(g, t)
    @objc [g::id{MPSGraph} absoluteWithTensor:t::id{MPSGraphTensor}
                                         name:"abs"::id{NSString}]::MPSGraphTensor
end

function activation(g, x, name, ::Type{T}) where {T}
    mul(a, b) = multiplicationWithPrimaryTensor(g, a, b, "mul")
    name == "linear" && return x
    name == "leaky" && return maximumWithPrimaryTensor(g, x, mul(x, constantWithScalar(g, 0.1, T)), "leaky")
    name == "logistic" && return mps_sigmoid(g, x)
    name == "swish" && return mul(x, mps_sigmoid(g, x))
    if name == "mish"
        # softplus as max(x, 0) + log(1 + exp(-|x|)), which cannot overflow in Float16
        e = exponentWithTensor(g, negativeWithTensor(g, absolute(g, x), "neg"), "exp")
        l = logarithmWithTensor(g, additionWithPrimaryTensor(g, e, constantWithScalar(g, 1.0, T), "add"), "log")
        sp = additionWithPrimaryTensor(g, maximumWithPrimaryTensor(g, x, constantWithScalar(g, 0.0, T), "relu"), l, "softplus")
        return mul(x, mps_tanh(g, sp))
    end
    throw(ArgumentError("activation `$name` is not supported on Metal"))
end

# Builds the trunk from the cfg blocks, taking each convolution's weights (with batch
# norm already folded in) from the CPU model. Sizes are tracked in Julia's
# (width, height, channels, batch) order; the graph itself is NCHW.
function build_graph(yolo::Yolo, ::Type{T}) where {T}
    g = MPSGraph()
    cfg = yolo.cfg
    batch = cfg[:batchsize]
    sz = (cfg[:width], cfg[:height], cfg[:channels], batch)
    xin = placeholderTensor(g, sz, Float32)
    x = T === Float32 ? xin : castTensor(g, xin, T, "cast_in")
    convs = [l for l in Flux.modules(yolo.chain) if l isa Flux.Conv]
    consts = Pair{MPSGraphTensor,MtlArray{T,4}}[]
    outs, sizes, heads, headsizes = MPSGraphTensor[], Any[], MPSGraphTensor[], Any[]
    nconv = 0
    for (cfg_idx, (blocktype, block)) in enumerate(cfg[:layerblocks])
        if blocktype === :convolutional
            c = convs[nconv += 1]
            k, s, f = block[:size], block[:stride], block[:filters]
            p = Bool(block[:pad]) ? div(k - 1, 2) : 0
            size(c.weight) == (k, k, sz[3], f) || error("convolution $nconv does not match its cfg block")
            # Flux convolves with a flipped kernel; MPSGraph cross-correlates
            w = MtlArray(T.(c.weight[end:-1:1, end:-1:1, :, :]))
            b = MtlArray(T.(reshape(c.bias, 1, 1, f, 1)))
            wp, bp = placeholderTensor(g, size(w), T), placeholderTensor(g, size(b), T)
            push!(consts, wp => w, bp => b)
            desc = MPSGraphConvolution2DOpDescriptor((s, s), (p, p, p, p), (1, 1), 1)
            x = convolution2DWithSourceTensor(g, x, wp, desc, "conv")
            x = additionWithPrimaryTensor(g, x, bp, "bias")
            x = activation(g, x, block[:activation], T)
            sz = ((sz[1] + 2p - k) ÷ s + 1, (sz[2] + 2p - k) ÷ s + 1, f, batch)
        elseif blocktype === :route
            idxs = map(l -> l < 0 ? cfg_idx + l : l + 1, vcat(block[:layers]))
            if haskey(block, :groups)
                length(idxs) == 1 || error("a grouped route takes one input layer")
                src = sizes[idxs[1]]
                n = src[3] ÷ block[:groups]
                x = slice(g, outs[idxs[1]], mps_axis(4, 3), block[:group_id] * n, n)
                sz = (src[1], src[2], n, batch)
            else
                x = length(idxs) == 1 ? outs[idxs[1]] : concat(g, outs[idxs], mps_axis(4, 3))
                sz = (sizes[idxs[1]][1], sizes[idxs[1]][2], sum(sizes[i][3] for i in idxs), batch)
            end
        elseif blocktype === :shortcut
            x = additionWithPrimaryTensor(g, x, outs[cfg_idx + block[:from]], "shortcut")
            x = activation(g, x, get(block, :activation, "linear"), T)
        elseif blocktype === :upsample
            s = block[:stride]
            w, h, ch, n = sz
            # nearest neighbour: repeat each pixel s times along width and height
            x = reshapeTensor(g, x, mpsshape((1, w, 1, h, ch, n)), "reshape")
            x = broadcastTensor(g, x, mpsshape((s, w, s, h, ch, n)), "upsample")
            sz = (s * w, s * h, ch, n)
            x = reshapeTensor(g, x, mpsshape(sz), "reshape")
        elseif blocktype === :maxpool
            k, s = block[:size], block[:stride]
            pad = ObjectDetector.YOLO.MaxPoolLayer(k, s).pad
            desc = MPSGraphPooling2DOpDescriptor((k, k), (s, s), pad, (1, 1), false)
            x = maxPooling2DWithSourceTensor(g, x, desc, "maxpool")
            sz = ((sz[1] + pad[1] + pad[2] - k) ÷ s + 1, (sz[2] + pad[3] + pad[4] - k) ÷ s + 1, sz[3], batch)
        elseif blocktype === :yolo
            push!(heads, T === Float32 ? x : castTensor(g, x, Float32, "cast_out"))
            push!(headsizes, sz)
        else
            throw(ArgumentError("`$blocktype` layers are not supported on Metal"))
        end
        push!(outs, x)
        push!(sizes, sz)
    end
    nconv == length(convs) || error("the model has convolutions the cfg does not describe")
    return g, xin, heads, consts, headsizes
end

end # module
