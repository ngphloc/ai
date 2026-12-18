/**
 * AI: Artificial Intelligent Project
 * (C) Copyright by Loc Nguyen's Academic Network
 * Project homepage: ai.locnguyen.net
 * Email: ng_phloc@yahoo.com
 * Phone: +84-975250362
 */
package net.ea.ann.ir;

import net.ea.ann.ir.Corpus.RecordCorpus;
import net.ea.ann.ir.MLAbstract.RasterMatrixMLGeneral;
import net.ea.ann.ir.Record.RasterRecord;
import net.ea.ann.ir.ml.ProxyNCA;

/**
 * This class is the default implementation of information Retrieval (IR) system based on Proxy-NCA (Proxy-Neighborhood Component Analysis) algorithm.
 * @author Loc Nguyen
 * @version 1.0
 *
 */
public class IRProxyNCA extends IRDefault {
	
	
	/**
	 * Serial version UID for serializable class. 
	 */
	private static final long serialVersionUID = 1L;

	
	/**
	 * Default constructor.
	 */
	public IRProxyNCA() {
		super();
		if (this.ml instanceof ProxyNCA) {
			((ProxyNCA)this.ml).getConfig().putAll(this.config);
			this.config.putAll(((ProxyNCA)this.ml).getConfig());
		}
	}

	
	@Override
	protected RasterMatrixMLGeneral createML() {
		ProxyNCA ml = new ProxyNCA();
		if (this.config != null) {
			ml.getConfig().putAll(this.config);
			this.config.putAll(ml.getConfig());
		}
		return ml;
	}


	@Override
	public boolean build(RecordCorpus<RasterRecord> corpus, boolean refresh) {
		((ProxyNCA)super.ml()).getConfig().putAll(this.config);
		return super.build(corpus, refresh);
	}


}
