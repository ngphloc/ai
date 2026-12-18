/**
 * AI: Artificial Intelligent Project
 * (C) Copyright by Loc Nguyen's Academic Network
 * Project homepage: ai.locnguyen.net
 * Email: ng_phloc@yahoo.com
 * Phone: +84-975250362
 */
package net.ea.ann.ir.ml;

import net.ea.ann.core.Id;
import net.ea.ann.core.NetworkConfig;
import net.ea.ann.core.Util;
import net.ea.ann.core.function.Function;
import net.ea.ann.core.value.Matrix;
import net.ea.ann.ir.Feature;
import net.ea.ann.ir.IRDefault;
import net.ea.ann.ir.Corpus.RasterCorpus;
import net.ea.ann.ir.Corpus.RecordCorpus;
import net.ea.ann.ir.Feature.MatrixFeature;
import net.ea.ann.ir.MLAbstract.RasterMatrixMLGeneral;
import net.ea.ann.ir.Record.RasterRecord;
import net.ea.ann.mane.beans.VGG;
import net.ea.ann.mane.beans.VGGExt;
import net.ea.ann.raster.RasterAbstract;
import net.ea.ann.raster.Size;

/**
 * This class implements the deep metric learning component based on Contrastive Loss.
 * @author Loc Nguyen
 * @version 1.0
 *
 */
public class ContrastiveLoss extends RasterMatrixMLGeneral {

	
	/**
	 * Serial version UID for serializable class. 
	 */
	private static final long serialVersionUID = 1L;

	
	/**
	 * Configuration.
	 */
	protected NetworkConfig config = new NetworkConfig();

	
	/**
	 * Core of contrastive loss model.
	 */
	protected ContrastiveLossCore core = null;

	
	/**
	 * Default constructor.
	 */
	public ContrastiveLoss() {
		this.config.put(RasterAbstract.NEURON_CHANNEL_FIELD, RasterAbstract.NEURON_CHANNEL_DEFAULT);
		this.config.put(VGG.MIDDLE_SIZE_FIELD, VGG.MIDDLE_SIZE_DEFAULT_TEXT);
		
		this.core = createCore();
		try {
			this.core.getConfig().putAll(this.config);
			this.config.putAll(this.core.getConfig());
		} catch (Throwable e) {Util.trace(e);}
	}


	/**
	 * Creating core contrastive loss model.
	 * @return core contrastive loss model.
	 */
	protected ContrastiveLossCore createCore() {
		ContrastiveLossCore core = new ContrastiveLossCore(paramGetNeuronChannel());
		try {
			if (this.config != null) {
				core.getConfig().putAll(this.config);
				this.config.putAll(core.getConfig());
			}
		} catch (Throwable e) {Util.trace(e);}
		return core;
	}

	
	@Override
	public MatrixFeature featureOf(RasterRecord record) {
		if (this.core == null || record == null || record.raster() == null) return null;
		Matrix output = this.core.evaluate(record.raster());
		return output != null ? new Feature.MatrixFeature(output, record.raster()) : null;
	}

	
	/**
	 * Getting configuration.
	 * @return configuration.
	 */
	NetworkConfig getConfig() {return config;}

	
	@Override
	public boolean build(RasterCorpus corpus, boolean refresh) {
		if (this.core == null) return false;
		try {
			this.core.getConfig().putAll(this.config);
		} catch (Throwable e) {Util.trace(e);}
		
		if (refresh) {
			Size middleSize = paramGetVGGMiddleSize();
			return this.core.learnRaster(corpus.rasters(), middleSize, middleSize) != null;
		}
		else
			return this.core.learnRaster(corpus.rasters()) != null;
	}

	
	/**
	 * Getting neuron channel.
	 * @return neuron channel.
	 */
	int paramGetNeuronChannel() {
		int neuronChannel = config.getAsInt(RasterAbstract.NEURON_CHANNEL_FIELD);
		return neuronChannel < 1 ? RasterAbstract.NEURON_CHANNEL_DEFAULT : neuronChannel;
	}
	
	
	/**
	 * Setting neuron channel.
	 * @param neuronChannel neuron channel.
	 * @return this model.
	 */
	ContrastiveLoss paramSetNeuronChannel(int neuronChannel) {
		neuronChannel = neuronChannel < 1 ? RasterAbstract.NEURON_CHANNEL_DEFAULT : neuronChannel;
		config.put(RasterAbstract.NEURON_CHANNEL_FIELD, neuronChannel);
		return this;
	}
	
	
	/**
	 * Getting VGG middle size.
	 * @return VGG middle size.
	 */
	Size paramGetVGGMiddleSize() {
		String sizeText = config.containsKey(VGG.MIDDLE_SIZE_FIELD) ? config.getAsString(VGG.MIDDLE_SIZE_FIELD) : VGG.MIDDLE_SIZE_DEFAULT_TEXT;
		return VGG.paramGetVGGMiddleSize(sizeText);
	}
	
	
	/**
	 * Setting VGG middle size.
	 * @param middleSize VGG middle size.
	 * @return this model.
	 */
	ContrastiveLoss paramSetVGGMiddleSize(Size middleSize) {
		int width = middleSize.width < 1 ? VGG.MINSIZE : middleSize.width;
		int height = middleSize.height < 1 ? VGG.MINSIZE : middleSize.height;
		config.put(VGG.MIDDLE_SIZE_FIELD, width + ", " + height);
		return this;
	}
	
	
	/**
	 * Creating information retrieval system based on contrastive loss.
	 * @return information retrieval system based on contrastive loss.
	 */
	public static IRDefault createIRContrastiveLoss() {return new IRContrastiveLoss();}
	
	
}



/**
 * This class implements the core of contrastive loss in deep metric learning.
 * @author Loc Nguyen
 * @version 1.0
 *
 */
class ContrastiveLossCore extends VGGExt {

	
	/**
	 * Serial version UID for serializable class. 
	 */
	private static final long serialVersionUID = 1L;
	
	
	/**
	 * Constructor with neuron channel, activation function, convolutional activation function, and identifier reference.
	 * @param neuronChannel neuron channel.
	 * @param activateRef activation function.
	 * @param convActivateRef convolutional activation function.
	 * @param idRef identifier reference.
	 */
	public ContrastiveLossCore(int neuronChannel, Function activateRef, Function convActivateRef, Id idRef) {
		super(neuronChannel, activateRef, convActivateRef, idRef);
	}

	
	/**
	 * Constructor with neuron channel, activation function, and convolutional activation function.
	 * @param neuronChannel neuron channel.
	 * @param activateRef activation function.
	 * @param convActivateRef convolutional activation function.
	 */
	public ContrastiveLossCore(int neuronChannel, Function activateRef, Function convActivateRef) {
		this(neuronChannel, activateRef, convActivateRef, null);
	}

	
	/**
	 * Constructor with neuron channel and activation function.
	 * @param neuronChannel neuron channel.
	 * @param activateRef activation function.
	 */
	public ContrastiveLossCore(int neuronChannel, Function activateRef) {this(neuronChannel, activateRef, null, null);}

	
	/**
	 * Constructor with neuron channel.
	 * @param neuronChannel neuron channel.
	 */
	public ContrastiveLossCore(int neuronChannel) {this(neuronChannel, null, null, null);}


}



/**
 * This class is the implementation of information Retrieval (IR) system based on contrastive loss.
 * @author Loc Nguyen
 * @version 1.0
 *
 */
class IRContrastiveLoss extends IRDefault {
	
	
	/**
	 * Serial version UID for serializable class. 
	 */
	private static final long serialVersionUID = 1L;

	
	/**
	 * Default constructor.
	 */
	public IRContrastiveLoss() {
		super();
		if (this.ml instanceof ContrastiveLoss) {
			((ContrastiveLoss)this.ml).getConfig().putAll(this.config);
			this.config.putAll(((ContrastiveLoss)this.ml).getConfig());
		}
	}

	
	@Override
	protected RasterMatrixMLGeneral createML() {
		ContrastiveLoss ml = new ContrastiveLoss();
		if (this.config != null) {
			ml.getConfig().putAll(this.config);
			this.config.putAll(ml.getConfig());
		}
		return ml;
	}


	@Override
	public boolean build(RecordCorpus<RasterRecord> corpus, boolean refresh) {
		((ContrastiveLoss)super.ml()).getConfig().putAll(this.config);
		return super.build(corpus, refresh);
	}


}


